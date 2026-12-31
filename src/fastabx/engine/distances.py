"""How the distances of the groups are obtained: read the features, and compare them in one of three ways."""

from collections.abc import Generator, Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Protocol, Self

import numpy as np
import polars as pl
import torch
from torch import Tensor

from fastabx.accessor import Accessor, ArrayLike, Batch
from fastabx.alignment import Alignment
from fastabx.constraints import ConstraintMask, Constraints
from fastabx.distance import (
    Distance,
    angular_distance,
    angular_paired_from_norms,
    distance_matrix,
    frame_norms,
    paired_distance_function,
    unit_angular_distance,
    unit_frames,
)
from fastabx.engine.count import (
    CellCounts,
    GroupDistances,
    GroupMask,
    Pairs,
    constraint_mask,
    count_small_groups,
    flatten,
)
from fastabx.engine.plan import (
    GROUP_COLUMNS,
    chunk_shape,
    fits_in_gather,
    launch_cost,
    length_blocks,
    matrix_blocks,
    pair_blocks,
    share_groups,
    split_groups,
)
from fastabx.limits import Limits, Strategy
from fastabx.task import Task

__all__ = []


class Reader(Protocol):
    """What the scoring engine needs to read features. Every :py:class:`.Accessor` is one."""

    @property
    def device(self) -> torch.device:
        """Device of the features."""
        ...

    def lengths(self, indices: list[int]) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
        """See :py:meth:`.Accessor.lengths`."""
        ...

    def batched(self, indices: ArrayLike) -> Batch:
        """See :py:meth:`.Accessor.batched`."""
        ...


@dataclass(frozen=True, slots=True)
class UnitFrames:
    """Read the features of an accessor with their frames normalized, once per read. The accessor is left unchanged."""

    accessor: Accessor

    @property
    def device(self) -> torch.device:
        """Device of the features."""
        return self.accessor.device

    def lengths(self, indices: list[int]) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
        """Return the number of frames of each datapoint."""
        return self.accessor.lengths(indices)

    def batched(self, indices: ArrayLike) -> Batch:
        """Gather the given datapoints, and normalize their frames."""
        batch = self.accessor.batched(indices)
        return Batch(unit_frames(batch.data), batch.sizes)


def reader(accessor: Accessor, distance: Distance) -> tuple[Reader, Distance]:
    """Return how to read features to compare many sequences to many others, and the distance between what is read.

    Frames are then normalized once per read, and not once per comparison.
    """
    if distance is angular_distance:
        return UnitFrames(accessor), unit_angular_distance
    return accessor, distance


@dataclass(frozen=True, slots=True)
class InverseNorms:
    """The inverse of the norm of each frame of some datapoints, computed once for all the pairs they belong to.

    Lists of pairs read the same frames many times. Normalizing them each time would take longer than
    comparing them.

    :param values: The inverse norms, one datapoint after the other: 0 for a null frame, and in a last additional value
        for the padding.
    :param starts: Where each datapoint starts in ``values``, by datapoint index.
    :param lengths: The number of frames of each datapoint, by datapoint index.
    :param has_null: Whether there are null frames.
    """

    values: Tensor
    starts: Tensor
    lengths: Tensor
    has_null: bool

    @classmethod
    def read(cls, accessor: Accessor, items: np.ndarray) -> Self | None:
        """Read the given datapoints once. Return ``None`` if they must be normalized before they are compared.

        :param accessor: The dataset's :py:class:`.Accessor`.
        :param items: The datapoint indices, without duplicates.
        """
        lengths = accessor.lengths(items.tolist())
        order = lengths.argsort(kind="stable")
        items, lengths = items[order], lengths[order]
        values, has_null = [], False
        for start, stop in length_blocks(lengths, Strategy.length_ratios[0]):
            batch = accessor.batched(items[start:stop])
            found = frame_norms(batch.data)
            if found is None:
                return None
            norms, null = found
            in_item = torch.arange(norms.size(1), device=norms.device) < batch.sizes.unsqueeze(1)
            inverse = norms.reciprocal_()
            if null is not None:
                inverse.masked_fill_(null, 0)
                has_null = has_null or bool((null & in_item).any())
            values.append(inverse[in_item])
        by_item = np.zeros((2, int(items.max()) + 1), dtype=np.int64)
        by_item[:, items] = lengths.cumsum() - lengths, lengths
        starts, all_lengths = torch.from_numpy(by_item).to(accessor.device)
        return cls(torch.cat([*values, values[0].new_zeros(1)]), starts, all_lengths, has_null)

    def padded(self, items: Tensor, length: int) -> Tensor:
        """Return the ``(len(items), length)`` inverse norms of some datapoints, padded with 0."""
        frames = torch.arange(length, device=items.device)
        padding = frames >= self.lengths[items].unsqueeze(1)
        return self.values[(self.starts[items].unsqueeze(1) + frames).masked_fill_(padding, -1)]


def grouped_distances(
    x: Batch,
    targets: Batch,
    distance: Distance,
    *,
    alignment: Alignment,
    max_rows: int,
    max_elements: int | None = None,
) -> Tensor:
    """Distance matrix between every ``x`` and every target, in as few launches as possible.

    The comparisons are split into blocks of at most ``max_rows`` targets and at most ``max_elements`` lattice
    elements, to bound the peak memory cost.
    The output preserves the distance/alignment result dtype, which may differ from the feature dtype.

    :param x: The X samples, padded to a common length.
    :param targets: The targets (for a group, the A samples first, then every cell's B samples), padded to a common
        length.
    :param distance: The distance function to use.
    :param alignment: The alignment used to reduce the frame-level cost lattice to one distance per pair.
        Bypassed when every sample is pooled (time dimension of 1).
    :param max_rows: Maximum number of target rows compared in one go, from ``Limits.max_score_chunk_rows``.
    :param max_elements: Maximum number of elements of the frame-level lattice built in one go, from
        ``Limits.max_lattice_elements``. ``None`` for no limit.
    :returns: A ``(x.size(0), targets.size(0))`` tensor of distances.
    """
    nx, total = x.data.size(0), targets.data.size(0)
    frames_per_pair = x.data.size(1) * targets.data.size(1)
    x_rows, t_rows = chunk_shape(nx, total, frames_per_pair, max_rows=max_rows, max_elements=max_elements)

    def compare(x_block: slice, t_block: slice) -> Tensor:
        return distance_matrix(
            x.data[x_block],
            x.sizes[x_block],
            targets.data[t_block],
            targets.sizes[t_block],
            distance,
            alignment=alignment,
            symmetric=False,
        )

    first = compare(slice(0, x_rows), slice(0, t_rows))
    if x_rows == nx and t_rows == total:
        return first
    out = first.new_empty(nx, total)
    out[:x_rows, :t_rows] = first
    for t_start in range(0, total, t_rows):
        for x_start in range(0, nx, x_rows):
            if t_start or x_start:
                x_block, t_block = slice(x_start, x_start + x_rows), slice(t_start, t_start + t_rows)
                out[x_block, t_block] = compare(x_block, t_block)
    return out


def distances_between(
    accessor: Reader, x: np.ndarray, targets: np.ndarray, distance: Distance, *, alignment: Alignment
) -> Tensor:
    """Distance matrix between two sets of datapoints, read and compared by blocks of similar lengths.

    :param accessor: The dataset's :py:class:`.Accessor`.
    :param x: The datapoint indices of X.
    :param targets: The datapoint indices of the targets.
    :param distance: The distance function to use.
    :param alignment: The alignment used to reduce the frame-level cost lattice to one distance per pair.
    :returns: A ``(len(x), len(targets))`` tensor of distances, in the order of ``x`` and ``targets``.
    """
    if not len(x) or not len(targets):
        msg = "There is nothing to compare"
        raise ValueError(msg)
    x_lengths, target_lengths = accessor.lengths(x.tolist()), accessor.lengths(targets.tolist())
    x_order, target_order = x_lengths.argsort(kind="stable"), target_lengths.argsort(kind="stable")
    x_blocks, target_blocks = matrix_blocks(
        x_lengths[x_order], target_lengths[target_order], launch_cost(accessor.device)
    )
    max_rows, max_elements = Limits.max_score_chunk_rows, Limits.max_lattice_elements

    def read_x() -> Generator[Batch, None, None]:
        for start, stop in x_blocks:
            yield accessor.batched(x[x_order[start:stop]])

    # The X are compared to every block of targets: keep them, unless they take too much memory.
    kept = list(read_x()) if x_lengths.sum() <= Limits.max_kept_frames else None
    out: Tensor | None = None
    x_rows, columns = (torch.from_numpy(order).to(accessor.device) for order in (x_order, target_order))
    for t_start, t_stop in target_blocks:
        batch = accessor.batched(targets[target_order[t_start:t_stop]])
        for (start, stop), batch_x in zip(x_blocks, kept or read_x(), strict=True):
            result = grouped_distances(
                batch_x, batch, distance, alignment=alignment, max_rows=max_rows, max_elements=max_elements
            )
            if out is None:
                out = result.new_empty(len(x), len(targets))
            out[x_rows[start:stop, None], columns[t_start:t_stop]] = result
    return out  # ty: ignore[invalid-return-type]


@dataclass(frozen=True, slots=True)
class MatrixLookup:
    """Where to find sequences in a matrix of distances.

    :param matrix: The distances between ``x`` and ``targets``.
    :param x: The sorted datapoint indices of the rows.
    :param targets: The sorted datapoint indices of the columns.
    """

    matrix: Tensor
    x: Tensor
    targets: Tensor

    def pairs(self, pairs: Pairs) -> Tensor:
        """Distance of each of the given pairs."""
        return self.matrix[torch.searchsorted(self.x, pairs.x), torch.searchsorted(self.targets, pairs.target)]

    def rows(self, lists: pl.Series) -> tuple[Tensor, ...]:
        """Rows of the X of each group."""
        values, lengths = flatten(lists, self.x.device)
        return torch.searchsorted(self.x, values).split(lengths.tolist())

    def columns(self, lists: pl.Series) -> tuple[Tensor, ...]:
        """Columns of the targets of each group."""
        values, lengths = flatten(lists, self.x.device)
        return torch.searchsorted(self.targets, values).split(lengths.tolist())


def paired_distances(
    accessor: Accessor,
    pairs: Pairs,
    paired_distance: Distance,
    *,
    alignment: Alignment,
    inverse_norms: InverseNorms | None = None,
) -> Tensor:
    """Distance between the X and the target of every pair.

    Since the targets compared at once have the same length, their ``(n, s1, s2)`` frame distances are a valid
    ``(n, 1, s1, s2)`` lattice for the alignment: one X per row, against a single target length.

    With ``inverse_norms``, the angular distance is computed from them instead of calling ``paired_distance``.
    """
    order = (pairs.target_length * (pairs.x_length.max() + 1) + pairs.x_length).argsort()
    x_items, target_items = pairs.x[order], pairs.target[order]
    x, target, x_lengths, target_lengths = (
        values.cpu().numpy() for values in (x_items, target_items, pairs.x_length[order], pairs.target_length[order])
    )
    results = []
    blocks = list(pair_blocks(x_lengths, target_lengths))
    for start, stop in blocks:
        batch_x, batch_target = accessor.batched(x[start:stop]), accessor.batched(target[start:stop])
        if inverse_norms is None:
            cost = paired_distance(batch_x.data, batch_target.data)
        else:
            cost = angular_paired_from_norms(
                batch_x.data,
                batch_target.data,
                inverse_norms.padded(x_items[start:stop], batch_x.data.size(1)),
                inverse_norms.padded(target_items[start:stop], batch_target.data.size(1)),
                has_null=inverse_norms.has_null,
            )
        if cost.size(1) == 1 and cost.size(2) == 1:
            result = cost.squeeze(2, 1)
        else:
            result = alignment(cost.unsqueeze(1), batch_x.sizes, batch_target.sizes[:1], symmetric=False).squeeze(1)
        results.append(result)
    out = results[0].new_empty(order.size(0))
    for (start, stop), result in zip(blocks, results, strict=True):
        out[order[start:stop]] = result
    return out


def score_small_groups(
    task: Task, groups: pl.DataFrame, distance: Distance, *, alignment: Alignment
) -> Generator[CellCounts, None, None]:
    """Compare the pairs of small groups one by one, many at a time.

    :param task: The task the groups come from.
    :param groups: The small groups returned by :py:func:`split_groups`.
    :param distance: A built-in distance.
    :param alignment: The alignment used to reduce the frame-level cost lattice to one distance per pair.
    """
    paired_distance = paired_distance_function(distance)
    if paired_distance is None or groups.is_empty():
        return
    accessor = task.dataset.accessor
    inverse_norms = None
    if distance is angular_distance:
        items = pl.concat(
            [
                groups["index_x"].explode(empty_as_null=False),
                groups["index_a"].explode(empty_as_null=False),
                groups["index_b"].explode(empty_as_null=False).explode(empty_as_null=False),
            ]
        )
        inverse_norms = InverseNorms.read(accessor, items.unique().to_numpy())

    def distances_of(pairs: Pairs) -> Tensor:
        return paired_distances(accessor, pairs, paired_distance, alignment=alignment, inverse_norms=inverse_norms)

    yield from count_small_groups(task, groups, distances_of)


def describe_group(distances: Tensor, group: dict[str, list], constraints: ConstraintMask | None) -> GroupDistances:
    """Attach the cells of a group, given by its ``GROUP_COLUMNS``, and its constraints to its distances."""
    mask, na = None, len(group["index_a"])
    if constraints is not None:
        x, a, b = (
            torch.tensor(indices, dtype=torch.int64, device=constraints.device)
            for indices in (group["index_x"], group["index_a"], group["targets"][na:])
        )
        mask = GroupMask(constraints, x, a, b)
    return GroupDistances(distances, [na, *map(len, group["index_b"])], group["__pos"], mask)


def matrix_distances(
    task: Task,
    groups: pl.DataFrame,
    distance: Distance,
    *,
    alignment: Alignment,
    constraints: ConstraintMask | None = None,
) -> Generator[GroupDistances | CellCounts, None, None]:
    """Compute one matrix per cluster of groups, and yield the part of each group, or the counts of all their cells.

    :param task: The task the groups come from.
    :param groups: Groups with their cluster, from :py:func:`share_groups`.
    :param distance: The distance function to use.
    :param alignment: The alignment used to reduce the frame-level cost lattice to one distance per pair.
    :param constraints: The constraints to attach to the groups, if any.
    """
    accessor, distance = reader(task.dataset.accessor, distance)
    max_pairs = Strategy.max_pairs_counted_together.get(accessor.device.type, 0) if constraints is None else 0
    for cluster in groups.partition_by("cluster", maintain_order=True):
        x, targets = (cluster[name].explode(empty_as_null=False).to_numpy() for name in ("index_x", "targets"))
        if len(cluster) == 1:
            matrix = distances_between(accessor, x, targets, distance, alignment=alignment)
            yield describe_group(matrix, cluster.select(GROUP_COLUMNS).row(0, named=True), constraints)
            continue
        # Each sequence is once in the matrix.
        x, targets = np.unique(x), np.unique(targets)
        matrix = distances_between(accessor, x, targets, distance, alignment=alignment)
        lookup = MatrixLookup(
            matrix, *(torch.tensor(i, dtype=torch.int64, device=matrix.device) for i in (x, targets))
        )
        if cluster["pairs"].sum() <= max_pairs * len(cluster):
            yield from count_small_groups(task, cluster, lookup.pairs)
            continue
        for group, rows, columns in zip(
            cluster.select(GROUP_COLUMNS).iter_rows(named=True),
            lookup.rows(cluster["index_x"]),
            lookup.columns(cluster["targets"]),
            strict=True,
        ):
            yield describe_group(matrix[rows].index_select(1, columns), group, constraints)


def gathered_distances(
    task: Task,
    groups: pl.DataFrame,
    distance: Distance,
    *,
    alignment: Alignment,
    constraints: ConstraintMask | None = None,
) -> Generator[GroupDistances, None, None]:
    """Compute the distances of each group on its own, reading many groups of similar lengths at a time.

    Same parameters as :py:func:`matrix_distances`, for the groups that belong to no cluster. A single read has at most
    ``Limits.gather_chunk_rows`` rows and ``Limits.max_gathered_frames`` frames.
    """
    accessor, distance = reader(task.dataset.accessor, distance)
    max_rows, max_elements = Limits.max_score_chunk_rows, Limits.max_lattice_elements

    def compare(chunk: list[dict]) -> Generator[GroupDistances, None, None]:
        # In a symmetric group, X is the A block itself.
        items = [group["targets"] if task.is_symmetric else group["index_x"] + group["targets"] for group in chunk]
        batch = accessor.batched(list(chain.from_iterable(items)))
        stop = 0
        for group, indices in zip(chunk, items, strict=True):
            start, stop = stop, stop + len(indices)
            data, sizes = batch.data[start:stop], batch.sizes[start:stop]
            if group["longest"] < data.size(1):
                data = data[:, : group["longest"]].contiguous()
            nx, first = len(group["index_x"]), 0 if task.is_symmetric else len(group["index_x"])
            distances = grouped_distances(
                Batch(data[:nx], sizes[:nx]),
                Batch(data[first:], sizes[first:]),
                distance,
                alignment=alignment,
                max_rows=max_rows,
                max_elements=max_elements,
            )
            yield describe_group(distances, group, constraints)

    chunk, rows = [], 0
    for group in groups.sort("longest", maintain_order=True).select(*GROUP_COLUMNS, "longest").iter_rows(named=True):
        size = len(group["targets"]) + (0 if task.is_symmetric else len(group["index_x"]))
        # The groups are sorted by length, so the chunk would be padded to the length of this one.
        if chunk and not fits_in_gather(rows + size, group["longest"]):
            yield from compare(chunk)
            chunk, rows = [], 0
        chunk.append(group)
        rows += size
    if chunk:
        yield from compare(chunk)


def score_groups(
    task: Task, distance: Distance, *, alignment: Alignment, constraints: Constraints | None = None
) -> Iterator[GroupDistances | CellCounts]:
    """Compare the datapoints of every cell of a task, each group in the way that should be the fastest.

    The work is planned right away, and the distances are computed when iterating.

    :param task: The task to score.
    :param distance: The distance function to use.
    :param alignment: The alignment used to reduce the frame-level cost lattice to one distance per pair.
    :param constraints: The constraints that restrict the triplets, if any.
    :returns: The distances of each group or the counts of its cells, to give to :py:class:`GroupReducer`. Each cell of
        the task is in exactly one of them.
    """
    small, others = split_groups(task, distance, constraints=constraints)
    clusters, single = share_groups(task, others)
    mask = constraint_mask(task, constraints)
    return chain(
        score_small_groups(task, small, distance, alignment=alignment),
        matrix_distances(task, clusters, distance, alignment=alignment, constraints=mask),
        gathered_distances(task, single, distance, alignment=alignment, constraints=mask),
    )
