"""How the distances of the groups are obtained: compare their sequences in one of three ways."""

from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from itertools import chain

import numpy as np
import polars as pl
import torch
from torch import Tensor

from fastabx.accessor import Accessor, Batch
from fastabx.alignment import Alignment
from fastabx.constraints import ConstraintMask, Constraints
from fastabx.distance import (
    Distance,
    angular_distance,
    angular_paired_from_norms,
    distance_matrix,
    paired_distance_function,
)
from fastabx.engine.count import GroupDistances, GroupMask, PairDistances, constraint_mask
from fastabx.engine.pairs import Pairs, flatten, list_pairs
from fastabx.engine.plan import (
    GROUP_COLUMNS,
    chunk_shape,
    fits_in_gather,
    launch_cost,
    matrix_blocks,
    pair_blocks,
    share_groups,
    split_groups,
)
from fastabx.engine.read import InverseNorms, reader
from fastabx.limits import Limits, Strategy
from fastabx.task import Task

__all__ = []


def grouped_distances(
    x: Batch,
    targets: Batch,
    distance: Distance,
    *,
    alignment: Alignment,
    max_rows: int,
    max_elements: int,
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
        ``Limits.max_lattice_elements``.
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
    accessor: Accessor, x: np.ndarray, targets: np.ndarray, distance: Distance, *, alignment: Alignment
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
    x_lengths, target_lengths = accessor.lengths(x), accessor.lengths(targets)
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
    return out  # ty: ignore[invalid-explicit-return]


def locate(lists: pl.Series, items: Tensor) -> tuple[Tensor, ...]:
    """Find the positions of the integers of each list among some sorted items."""
    values, lengths = flatten(lists, items.device)
    return torch.searchsorted(items, values).split(lengths.tolist())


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

    def groups(self, index_x: pl.Series, targets: pl.Series) -> Generator[Tensor, None, None]:
        """Distances of each group, from the lists of their X and of their targets."""
        for rows, columns in zip(locate(index_x, self.x), locate(targets, self.targets), strict=True):
            yield self.matrix[rows].index_select(1, columns)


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


def list_small_groups(
    task: Task, groups: pl.DataFrame, distances_of: Callable[[Pairs], Tensor]
) -> Generator[PairDistances, None, None]:
    """List the pairs of small groups with their distances, about ``Limits.pairs_chunk`` pairs after the other.

    :param task: The task the groups come from.
    :param groups: Some rows of :py:func:`find_groups`.
    :param distances_of: Returns a new tensor with the distance of each of the given pairs.
    """
    chunk_ids = (groups["pairs"].cum_sum() - 1) // Limits.pairs_chunk
    for chunk in groups.with_columns(__chunk=chunk_ids).partition_by("__chunk", maintain_order=True):
        pairs, triplets = list_pairs(chunk, task.dataset.accessor, is_symmetric=task.is_symmetric)
        positions = chunk["__pos"].explode(empty_as_null=False).to_list()
        yield PairDistances(distances_of(pairs), pairs, positions, triplets)


def compare_small_groups(
    task: Task, groups: pl.DataFrame, distance: Distance, *, alignment: Alignment
) -> Generator[PairDistances, None, None]:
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

    yield from list_small_groups(task, groups, distances_of)


def describe_group(distances: Tensor, group: dict[str, list], constraints: ConstraintMask | None) -> GroupDistances:
    """Attach the cells of a group, given by its ``GROUP_COLUMNS``, and its constraints to its distances."""
    mask, na = None, len(group["index_a"])
    if constraints is not None:
        x, a, b = (
            torch.tensor(indices, dtype=torch.int64, device=constraints.device)
            for indices in (group["index_x"], group["index_a"], group["targets"][na:])
        )
        mask = GroupMask(constraints, x, a, b)
    rows = [na, *map(len, group["index_b"])]
    return GroupDistances(distances, rows, group["__pos"], group["index_x"], group["targets"], mask)


def matrix_distances(
    task: Task,
    groups: pl.DataFrame,
    distance: Distance,
    *,
    alignment: Alignment,
    constraints: ConstraintMask | None = None,
) -> Generator[GroupDistances | PairDistances, None, None]:
    """Compute one matrix per cluster of groups, and yield the part of each group, or the list of all their pairs.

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
            yield from list_small_groups(task, cluster, lookup.pairs)
            continue
        described = cluster.select(GROUP_COLUMNS).iter_rows(named=True)
        for group, distances in zip(described, lookup.groups(cluster["index_x"], cluster["targets"]), strict=True):
            yield describe_group(distances, group, constraints)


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

    def compare(chunk: list[tuple[dict, list[int]]]) -> Generator[GroupDistances, None, None]:
        batch = accessor.batched(list(chain.from_iterable(items for _, items in chunk)))
        stop = 0
        for group, items in chunk:
            start, stop = stop, stop + len(items)
            data, sizes = batch.data[start:stop], batch.sizes[start:stop]
            if group["longest"] < data.size(1):
                data = data[:, : group["longest"]].contiguous()
            nx, first = len(group["index_x"]), len(items) - len(group["targets"])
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
        # In a symmetric group, X is the A block itself.
        items = group["targets"] if task.is_symmetric else group["index_x"] + group["targets"]
        # The groups are sorted by length, so the chunk would be padded to the length of this one.
        if chunk and not fits_in_gather(rows + len(items), group["longest"]):
            yield from compare(chunk)
            chunk, rows = [], 0
        chunk.append((group, items))
        rows += len(items)
    if chunk:
        yield from compare(chunk)


def score_groups(
    task: Task, distance: Distance, *, alignment: Alignment, constraints: Constraints | None = None
) -> Iterator[GroupDistances | PairDistances]:
    """Compare the datapoints of every cell of a task, each group in the way that should be the fastest.

    The work is planned right away, and the distances are computed when iterating.

    :param task: The task to score.
    :param distance: The distance function to use.
    :param alignment: The alignment used to reduce the frame-level cost lattice to one distance per pair.
    :param constraints: The constraints that restrict the triplets, if any.
    :returns: The distances of each group or of many small ones, to give to :py:class:`GroupReducer`. Each cell of the
        task is in exactly one of them.
    """
    small, others = split_groups(task, distance, constraints=constraints)
    clusters, single = share_groups(task, others)
    mask = constraint_mask(task, constraints)
    return chain(
        compare_small_groups(task, small, distance, alignment=alignment),
        matrix_distances(task, clusters, distance, alignment=alignment, constraints=mask),
        gathered_distances(task, single, distance, alignment=alignment, constraints=mask),
    )
