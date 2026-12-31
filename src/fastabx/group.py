"""Grouped scoring engine: gather cells sharing the same (X, A) and reduce their distances to per-cell scores.

The distances of a group are obtained in one of three ways, whichever launches and computes the least:

- On GPU, small groups are scored many at a time, from a flat list of their (x, target) pairs, with a built-in distance
  and without constraints (:py:func:`score_small_groups`).
- Groups that compare many of the same sequences read their distances from a common matrix, computed by blocks of
  similar lengths. A large group is computed by blocks too (:py:func:`matrix_distances`).
- The others are read together, and compared one by one (:py:func:`gathered_distances`).

Each way yields the :py:class:`GroupDistances` of one group at a time, whose triplets are then counted by
:py:class:`GroupReducer`. On GPU this is slow for small groups: those of the first two ways are counted many at a time
instead, from the list of their pairs (:py:func:`count_small_groups`), and yielded as :py:class:`CellCounts`.
"""

import math
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Self

import numpy as np
import polars as pl
import torch
from torch import Tensor

from fastabx.accessor import Accessor, Batch, Reader
from fastabx.alignment import Alignment
from fastabx.constraints import ConstraintMask, Constraints, NoConstraintsError
from fastabx.distance import (
    Distance,
    angular_distance,
    angular_paired_from_norms,
    distance_matrix,
    frame_norms,
    paired_distance_function,
    reader,
)
from fastabx.task import Task
from fastabx.utils import gather_chunk_rows, max_lattice_elements, max_score_chunk_rows, reduction_flush_cols
from fastabx.verify import NaNDistanceError

__all__ = []

# Number of (x, a, b) triplets compared at once when counting under constraints. Each one costs a few bytes of
# boolean temporaries (its validity and two comparisons), so this bounds that step whatever the size of the group.
CONSTRAINED_COUNT_CHUNK = 2**24

# On each type of device, groups with at most this many (x, target) pairs are scored many at a time, from one flat list
# of pairs. Launching the computation of such a small group on a GPU costs more than the computation itself. Larger
# groups are scored one by one: comparing all their X to all their targets at once reads each sequence once, instead of
# once per pair. On CPU a launch is cheap and those repeated reads dominate, all the more with few threads or without
# MKL (as on macOS), where ``torch.bmm`` is slow: every group is scored one by one.
MAX_PAIRS_IN_SMALL_GROUP = {"cuda": 1024}

# Number of frames, padding included, read from the accessor at once. Without this limit, reading long sequences takes
# much more memory than the frame lattice. With 768 dimensions in float32, this is 100 MB.
MAX_GATHERED_FRAMES = 2**15

# Cost of launching one comparison of two batches of sequences on each type of device, as the number of frame distances
# computed in the same time. It only decides how the comparisons are laid out, never their result, and being wrong by a
# factor of a few barely changes the runtime.
LAUNCH_COST = {"cuda": 2**18, "cpu": 2**14}

# A matrix shared by several groups is read, compared and looked up in more steps than a group: count as many launches.
LAUNCHES_PER_CLUSTER = 4

# A shared matrix has at most this many times the pairs its groups need. The frames of a custom distance may cost far
# more than expected to compare: this bounds the time lost when they do.
MAX_WASTE = 6

# Groups that take longer than this many launches to compute are read by blocks of similar lengths.
LAUNCHES_IN_LARGE_GROUP = 16

# Maximum number of (x, target) pairs of the groups that share one matrix of distances: 128 MB in float32.
MAX_SHARED_PAIRS = 2**25

# How much longer the longest sequence of a block may be than its shortest one. The best of these is used.
LENGTH_RATIOS = (1.25, 1.5, 2.0, math.inf)

# Number of frames of the X of a matrix, up to which they are read once and kept while going through the targets.
MAX_KEPT_FRAMES = 4 * MAX_GATHERED_FRAMES

# Columns of a table of groups that describe its cells, as read by :py:func:`describe_group`.
GROUP_COLUMNS = ("index_x", "index_a", "__pos", "index_b", "targets")

# On each type of device, groups that share a matrix are also counted many at a time from the list of their pairs, when
# they have at most this many on average. Beyond, sorting each group by itself is faster.
MAX_PAIRS_COUNTED_TOGETHER = {"cuda": 2**15}

# Number of pairs of small groups that are listed at once. Each one costs a few dozen bytes of indices.
PAIRS_CHUNK = 2**20


@dataclass(frozen=True, slots=True)
class GroupMask:
    """The constraints of a group, evaluated block by block of B columns when its triplets are counted.

    :param constraints: The task's :py:class:`.ConstraintMask`.
    :param x: The X datapoint indices, on the device.
    :param a: The A datapoint indices, on the device.
    :param b: Every cell's B datapoint indices, concatenated, on the device.
    """

    constraints: ConstraintMask
    x: Tensor
    a: Tensor
    b: Tensor

    def block(self, start: int, end: int) -> Tensor:
        """Return the ``(nx, na, end - start)`` validity of the triplets with the B columns ``[start, end[``."""
        return self.constraints.block(self.x, self.a, self.b[start:end])


def mask_block(mask: Tensor | GroupMask, start: int, end: int, device: torch.device) -> Tensor:
    """Columns ``[start, end[`` of a constraint mask, as a boolean tensor on ``device``."""
    if isinstance(mask, GroupMask):
        return mask.block(start, end)
    return mask[:, :, start:end].to(device=device, dtype=torch.bool)


@dataclass(frozen=True, slots=True)
class GroupDistances:
    """The distances of a group of cells that share the same X and A sample sets.

    :param distances: The ``(nx, na + sum(nb))`` distances between the X and the targets: the A samples, then every
        cell's B samples.
    :param rows: The per-target row counts (``rows[0]`` = na, ``rows[1:]`` = nb per cell).
    :param positions: The position of each cell in the task's ``cells`` DataFrame, so that the scores can be written
        back in the original order.
    :param mask: The optional constraints of the group, evaluated on its ``(nx, na, sum(nb))`` triplets one block of B
        columns at a time. ``None`` when scoring without constraints.
    """

    distances: Tensor
    rows: list[int]
    positions: list[int]
    mask: GroupMask | None = None


@dataclass(frozen=True, slots=True)
class CellCounts:
    """The ABX counts of some cells.

    :param positions: The position of each cell in the task's ``cells`` DataFrame.
    :param doubled: The doubled ABX count of each cell.
    :param triplets: The number of triplets of each cell.
    """

    positions: list[int]
    doubled: Tensor
    triplets: Tensor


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


def fits_in_gather(rows: int, length: int) -> bool:
    """Whether ``rows`` sequences padded to ``length`` frames are within the limits of a single gather."""
    return rows <= gather_chunk_rows() and rows * length <= MAX_GATHERED_FRAMES


def condition_name(column: str) -> str:
    """Name of a condition in a table of groups, distinct from the other columns whatever the user calls it."""
    return f"__condition_{column}"


def find_groups(cells: pl.DataFrame, conditions: Sequence[str] = ()) -> pl.DataFrame:
    """Group the cells that share the same X and A sample sets.

    Each row is a group: its ``index_x`` and ``index_a``, the ``__pos`` positions of its cells in ``cells`` with
    their ``index_b``, and its number of ``(x, target)`` pairs, the targets being the A and every cell's B. The
    ``conditions`` are columns of ``cells`` to keep, read from the first cell of each group and named by
    :py:func:`condition_name`.
    """
    names = [condition_name(column) for column in conditions]
    return (
        cells.lazy()
        .select("index_x", "index_a", "index_b", *(pl.col(c).alias(condition_name(c)) for c in conditions))
        .with_row_index("__pos")
        .with_columns(__nb=pl.col("index_b").list.len().cast(pl.Int64))
        .group_by(["index_x", "index_a"], maintain_order=True)
        .agg("__pos", "index_b", pl.col("__nb").sum(), pl.col(names).first())
        .with_columns(pairs=pl.col("index_x").list.len() * (pl.col("index_a").list.len() + pl.col("__nb")))
        .select("index_x", "index_a", "__pos", "index_b", "pairs", *names)
        .collect()
    )


def constraint_mask(task: Task, constraints: Constraints | None) -> ConstraintMask | None:
    """Evaluate the constraints on the labels of the task, if there are any."""
    if constraints is None:
        return None
    device = task.dataset.accessor.device
    return ConstraintMask(task.dataset.labels, constraints, is_symmetric=task.is_symmetric, device=device)


def chunk_shape(
    nx: int, total: int, frames_per_pair: int, *, max_rows: int, max_elements: int | None
) -> tuple[int, int]:
    """Choose how many X rows and target rows are compared at once.

    At most ``max_rows`` targets, and at most ``max_elements`` elements in the ``(x rows, target rows, frames,
    frames)`` lattice. The X side is only split when a single target row per call would still exceed the budget.
    """
    targets = min(total, max_rows)
    if max_elements is None:
        return nx, targets
    pairs = max(1, max_elements // frames_per_pair)
    targets = max(1, min(targets, pairs // nx))
    return min(nx, max(1, pairs // targets)), targets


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
    :param max_rows: Maximum number of target rows compared in one go, from :py:func:`.max_score_chunk_rows`.
    :param max_elements: Maximum number of elements of the frame-level lattice built in one go, from
        :py:func:`.max_lattice_elements`. ``None`` for no limit.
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


def length_blocks(lengths: np.ndarray, ratio: float) -> list[tuple[int, int]]:
    """Split increasing lengths into ``[start, stop[`` blocks whose longest is at most ``ratio`` times the shortest.

    Each block fits in a gather, see :py:func:`fits_in_gather`, unless it is a single sequence.
    """
    max_rows, start, blocks = gather_chunk_rows(), 0, []
    while start < len(lengths):
        stop = int(lengths.searchsorted(lengths[start] * ratio, side="right"))
        rows = min(max_rows, MAX_GATHERED_FRAMES // int(lengths[stop - 1]))
        stop = min(stop, start + max(1, rows))
        blocks.append((start, stop))
        start = stop
    return blocks


def launch_cost(device: torch.device) -> int:
    """Return the ``LAUNCH_COST`` of a device."""
    return LAUNCH_COST.get(device.type, LAUNCH_COST["cuda"])


def matrix_blocks(
    x_lengths: np.ndarray, target_lengths: np.ndarray, launch: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Choose the blocks of X and of targets to compare, given their increasing lengths.

    Blocks of similar lengths need little padding, but there are more of them to launch: take the cheapest compromise.
    """
    padded = len(x_lengths) * int(x_lengths[-1]) * len(target_lengths) * int(target_lengths[-1])
    ratios = LENGTH_RATIOS if padded > launch else (math.inf,)

    def cost(blocks: tuple[list[tuple[int, int]], list[tuple[int, int]]]) -> int:
        frames = [
            sum((stop - start) * int(lengths[stop - 1]) for start, stop in side)
            for side, lengths in zip(blocks, (x_lengths, target_lengths), strict=True)
        ]
        return math.prod(frames) + len(blocks[0]) * len(blocks[1]) * launch

    return min(((length_blocks(x_lengths, r), length_blocks(target_lengths, r)) for r in ratios), key=cost)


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
    max_rows, max_elements = max_score_chunk_rows(), max_lattice_elements()

    def read_x() -> Generator[Batch, None, None]:
        for start, stop in x_blocks:
            yield accessor.batched(x[x_order[start:stop]])

    # The X are compared to every block of targets: keep them, unless they take too much memory.
    kept = list(read_x()) if x_lengths.sum() <= MAX_KEPT_FRAMES else None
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


def grouped_contributions(dxa: Tensor, dxb_all: Tensor, mask: Tensor | GroupMask | None = None) -> Tensor:
    """Per-B-column ABX count of a group, **doubled** so that it is an exact integer.

    Each ``(x, a, b)`` triplet counts 2 when X is closer to A than to B, 1 on a tie and 0 otherwise, which is twice
    ``0.5 * (1 - sign(dxa - dxb))``. Without a mask each X row of ``dxa`` is sorted once and every B is located in
    it by binary search, in ``O(nx (na + nb) log na)`` time and ``O(nx nb)`` memory, instead of materialising every
    triplet. With a mask, see :py:func:`masked_contributions`.

    :param dxa: The shared ``(nx, na)`` X-to-A distance (diagonal already set to infinity for symmetric cells).
    :param dxb_all: The concatenation of every cell's B columns, ``(nx, sum(b_rows))``.
    :param mask: The optional per-triplet constraints, see :py:func:`masked_contributions`.
    :returns: A 1D ``(dxb_all.size(1),)`` int64 tensor of doubled counts.
    """
    if mask is not None:
        return masked_contributions(dxa, dxb_all, mask)[0]
    if dxa.dtype in {torch.float16, torch.bfloat16}:  # Widening is exact and keeps every comparison unchanged.
        dxa, dxb_all = dxa.float(), dxb_all.float()
    sorted_dxa = dxa.sort(dim=1).values
    dxb_all = dxb_all.contiguous()
    closer = torch.searchsorted(sorted_dxa, dxb_all, side="left")  # number of A with dxa < dxb
    closer_or_tied = torch.searchsorted(sorted_dxa, dxb_all, side="right")  # number of A with dxa <= dxb
    return (closer + closer_or_tied).sum(dim=0)


def masked_contributions(dxa: Tensor, dxb_all: Tensor, mask: Tensor | GroupMask) -> tuple[Tensor, Tensor]:
    """Doubled per-B-column ABX counts over the valid triplets only, and the number of valid triplets per column.

    The triplets are compared in chunks of B columns of at most ``CONSTRAINED_COUNT_CHUNK`` triplets, and
    the validity of each chunk is only built when it is compared.

    :param dxa: The shared ``(nx, na)`` X-to-A distance (diagonal already set to infinity for symmetric cells).
    :param dxb_all: The concatenation of every cell's B columns, ``(nx, sum(b_rows))``.
    :param mask: Either a :py:class:`GroupMask`, or a ``(nx, na, sum(b_rows))`` tensor that is nonzero for the valid
        triplets (every cell's ``(nx, na, nb)`` mask concatenated along the B axis, in the same order as the B
        blocks of ``dxb_all``), possibly on another device.
    :returns: Two 1D ``(dxb_all.size(1),)`` int64 tensors: the doubled counts and the valid triplet counts.
    """
    nx, na = dxa.size()
    total = dxb_all.size(1)
    doubled = torch.empty(total, dtype=torch.int64, device=dxa.device)
    valid_counts = torch.empty(total, dtype=torch.int64, device=dxa.device)
    step = max(1, CONSTRAINED_COUNT_CHUNK // (nx * na))
    dxa = dxa.unsqueeze(2)
    for start in range(0, total, step):
        end = min(start + step, total)
        dxb = dxb_all[:, None, start:end]
        valid = mask_block(mask, start, end, dxa.device)
        closer = ((dxa < dxb) & valid).sum(dim=(0, 1))
        tied = ((dxa == dxb) & valid).sum(dim=(0, 1))
        doubled[start:end] = 2 * closer + tied
        valid_counts[start:end] = valid.sum(dim=(0, 1))
    return doubled, valid_counts


def flatten(lists: pl.Series, device: torch.device) -> tuple[Tensor, Tensor]:
    """Concatenate a series of non-empty lists of integers, and return the result with the length of each list."""
    values, lengths = lists.explode(empty_as_null=False), lists.list.len()
    # ``torch.tensor`` copies: polars exposes read-only buffers.
    return (
        torch.tensor(values.to_numpy(), dtype=torch.int64, device=device),
        torch.tensor(lengths.to_numpy(), dtype=torch.int64, device=device),
    )


def offsets(counts: Tensor) -> Tensor:
    """Where each segment starts in the concatenation of consecutive segments of the given sizes."""
    return counts.cumsum(0) - counts


@dataclass(frozen=True, slots=True)
class Pairs:
    """Every ``(x, target)`` pair of a chunk of small groups. A "row" is one X of one group.

    :param x: The datapoint index of X, for each pair.
    :param target: The datapoint index of the target.
    :param x_length: The number of frames of X.
    :param target_length: The number of frames of the target.
    :param row: The row of the pair.
    :param cell: The cell of the target, or -1 when the target is an A.
    :param self_pair: Whether X is compared to itself, in a symmetric group.
    """

    x: Tensor
    target: Tensor
    x_length: Tensor
    target_length: Tensor
    row: Tensor
    cell: Tensor
    self_pair: Tensor


def pairs_with_targets(row_group: Tensor, per_group: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Pair every row to every target of its group.

    :param row_group: The group of each row.
    :param per_group: The number of targets of each group, whose targets are stored one group after the other.
    :returns: For each pair its row, the location of its target, and the rank of that target in the group.
    """
    counts = per_group[row_group]
    row = torch.repeat_interleave(counts)
    rank = torch.arange(row.size(0), device=row.device) - offsets(counts)[row]
    return row, offsets(per_group)[row_group][row] + rank, rank


def list_pairs(groups: pl.DataFrame, accessor: Accessor, *, is_symmetric: bool) -> tuple[Pairs, Tensor]:
    """List every pair of the given groups, and count the triplets of each of their cells.

    :param groups: Some rows of :py:func:`find_groups`.
    :param accessor: The dataset's :py:class:`.Accessor`. The pairs are built on its device.
    :param is_symmetric: Whether X and A are the same set.
    :returns: The pairs, and the number of triplets of each cell, in the order of the ``__pos`` lists.
    """
    device = accessor.device
    x, nx = flatten(groups["index_x"], device)
    a, na = flatten(groups["index_a"], device)
    b, nb = flatten(groups["index_b"].explode(empty_as_null=False), device)
    num_cells = torch.tensor(groups["__pos"].list.len().to_numpy(), dtype=torch.int64, device=device)
    cell_group = torch.repeat_interleave(num_cells)
    b_per_group = torch.zeros_like(nx).index_add_(0, cell_group, nb)
    b_cell = torch.repeat_interleave(nb)

    row_group = torch.repeat_interleave(nx)
    row_a, at_a, rank_a = pairs_with_targets(row_group, na)
    row_b, at_b, _ = pairs_with_targets(row_group, b_per_group)
    self_pair = torch.zeros(row_a.size(0) + row_b.size(0), dtype=torch.bool, device=device)
    if is_symmetric:
        rank_x = torch.arange(x.size(0), device=device) - offsets(nx)[row_group]
        self_pair[: row_a.size(0)] = rank_a == rank_x[row_a]
    row = torch.cat([row_a, row_b])
    targets, at = torch.cat([a, b]), torch.cat([at_a, a.size(0) + at_b])
    x_lengths, target_lengths = (
        torch.tensor(accessor.lengths(indices.tolist()), dtype=torch.int64, device=device) for indices in (x, targets)
    )
    pairs = Pairs(
        x=x[row],
        target=targets[at],
        x_length=x_lengths[row],
        target_length=target_lengths[at],
        row=row,
        cell=torch.cat([torch.full_like(row_a, -1), b_cell[at_b]]),
        self_pair=self_pair,
    )
    return pairs, nb * (na * (na - 1 if is_symmetric else nx))[cell_group]


def pair_blocks(x_lengths: np.ndarray, target_lengths: np.ndarray) -> Generator[tuple[int, int], None, None]:
    """Split pairs sorted by target length, then by X length, into the ``[start, stop[`` blocks compared at once.

    The targets of a block all have the same length. It has at most :py:func:`.gather_chunk_rows` and
    :py:func:`.max_score_chunk_rows` pairs. Once padded, its X and its targets have at most
    ``MAX_GATHERED_FRAMES`` frames each, and its lattice at most :py:func:`.max_lattice_elements` elements.
    """
    max_rows, max_elements = min(gather_chunk_rows(), max_score_chunk_rows()), max_lattice_elements()
    starts = np.flatnonzero(np.diff(target_lengths, prepend=-1)).tolist()
    for first, last in zip(starts, [*starts[1:], len(target_lengths)], strict=True):
        stop = last
        while stop > first:  # Backwards: the last X is the longest of the block, so it gives the padded length.
            x_length, target_length = int(x_lengths[stop - 1]), int(target_lengths[first])
            rows = min(
                max_rows,
                max_elements // (x_length * target_length),
                MAX_GATHERED_FRAMES // max(x_length, target_length),
            )
            start = max(first, stop - max(1, rows))
            yield start, stop
            stop = start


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
        for start, stop in length_blocks(lengths, LENGTH_RATIOS[0]):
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


def paired_contributions(distances: Tensor, pairs: Pairs, num_cells: int) -> Tensor:
    """Doubled ABX count of each cell, as in :py:func:`grouped_contributions`, for the pairs of many groups at once.

    All the pairs are sorted by row, and by distance within a row. For each B, the A that are closer to X, and those
    that are at most as far, are then read from the running count of A at both ends of its run of equal distances.
    """
    order = distances.argsort(stable=True)
    order = order[pairs.row[order].argsort(stable=True)]
    distance, row, cell = distances[order], pairs.row[order], pairs.cell[order]
    new_row = torch.ones_like(row, dtype=torch.bool)
    new_row[1:] = row[1:] != row[:-1]
    new_run = new_row.clone()
    new_run[1:] |= distance[1:] != distance[:-1]

    a_up_to = torch.zeros(len(order) + 1, dtype=torch.int64, device=order.device)  # Number of A before each pair.
    a_up_to[1:] = (cell < 0).cumsum(0)
    run_starts, row_starts = new_run.nonzero().squeeze(1), new_row.nonzero().squeeze(1)
    run_ends = torch.cat([run_starts[1:], run_starts.new_tensor([len(order)])])
    # Runs never straddle two rows, so each one counts from the start of its own row.
    row_of_run = new_row.cumsum(0)[run_starts] - 1
    doubled = a_up_to[run_starts] + a_up_to[run_ends] - 2 * a_up_to[row_starts][row_of_run]
    per_pair = doubled[new_run.cumsum(0) - 1]
    is_b = cell >= 0
    return per_pair.new_zeros(num_cells).index_add_(0, cell[is_b], per_pair[is_b])


def split_groups(
    task: Task, distance: Distance, *, constraints: Constraints | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split the groups of a task between those whose pairs are listed and compared many at a time, and the others.

    Only small groups on GPU, without constraints and with a built-in distance, are in the first set: a custom
    :py:class:`.Distance` compares two whole batches, not pairs.
    """
    groups = find_groups(task.cells, [column for columns in condition_columns(task) for column in columns])
    if constraints is not None or paired_distance_function(distance) is None:
        return groups.clear(), groups
    small = groups["pairs"] <= MAX_PAIRS_IN_SMALL_GROUP.get(task.dataset.accessor.device.type, 0)
    return groups.filter(small), groups.filter(~small)


def condition_columns(task: Task) -> list[list[str]]:
    """Columns of the cells holding each of the BY and ACROSS conditions."""
    columns = [[c] for c in task.by] + [[c, f"{c}_x"] for c in task.across]
    return [names for names in columns if set(names) <= set(task.cells.columns)]


def count_unique(cluster: np.ndarray, lists: pl.Series) -> np.ndarray:
    """Count the distinct integers in the lists of each cluster."""
    values = lists.explode(empty_as_null=False).to_numpy().astype(np.int64)
    span = int(values.max()) + 1
    codes = pl.Series(np.repeat(cluster, lists.list.len().to_numpy()) * span + values)
    return np.bincount(codes.unique().to_numpy() // span)


def number_clusters(groups: pl.DataFrame, columns: list[str]) -> np.ndarray:
    """Number the clusters of groups that agree on some conditions, split into parts of ``MAX_SHARED_PAIRS`` pairs."""
    key = pl.struct(map(condition_name, columns)).rank("dense") if columns else pl.lit(0)
    part = (pl.col("pairs").cum_sum().over("__key") - 1) // MAX_SHARED_PAIRS
    return (
        groups.with_columns(__key=key)
        .with_columns(__part=part)
        .select(cluster=pl.struct("__key", "__part").rank("dense").cast(pl.Int64) - 1)["cluster"]
        .to_numpy()
    )


def share_groups(task: Task, groups: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Find which groups should read their distances from a common matrix.

    Groups that have some conditions in common compare many of the same sequences. A cluster of such groups launches a
    single computation, but it compares all their X to all their targets, and some of those pairs may belong to no
    group. The clusters are the groups that agree on every BY and ACROSS condition, or on all of them but one: use the
    cheapest of these, and leave out the groups that are cheaper to score on their own.

    A group that is too large to be gathered at once, or that is worth splitting into blocks of similar lengths, makes
    a cluster by itself.

    :param task: The task the groups come from.
    :param groups: Some groups from :py:func:`split_groups`.
    :returns: The groups that belong to a cluster, and the others. They have three more columns: ``targets``, their A
        then every cell's B, the length of their ``longest`` sequence, and the number of their ``cluster``.
    """
    accessor = task.dataset.accessor
    launch = launch_cost(accessor.device)
    flat_b = pl.col("index_b").list.eval(pl.element().explode(empty_as_null=False))
    groups = groups.with_columns(targets=pl.concat_list("index_a", flat_b))
    if groups.is_empty():
        empty = groups.with_columns(longest=pl.lit(0), cluster=pl.lit(0))
        return empty, empty
    pairs = groups["pairs"].to_numpy().astype(np.int64)
    longest, mean_length = group_lengths(accessor, groups)

    cluster, is_shared = np.arange(len(groups)), np.zeros(len(groups), dtype=bool)
    lowest = pairs.sum() * mean_length**2 + len(groups) * launch
    conditions = condition_columns(task)
    subsets = [conditions, *(conditions[:i] + conditions[i + 1 :] for i in range(len(conditions)))]
    for subset in subsets if conditions else []:
        candidate = number_clusters(groups, [column for columns in subset for column in columns])
        size, needed = np.bincount(candidate), np.bincount(candidate, weights=pairs)
        product = count_unique(candidate, groups["index_x"]) * count_unique(candidate, groups["targets"])
        shared = product * mean_length**2 + LAUNCHES_PER_CLUSTER * launch
        apart = needed * mean_length**2 + size * launch
        keep = (size > 1) & (shared < apart) & (product <= np.minimum(MAX_WASTE * needed, 2 * MAX_SHARED_PAIRS))
        cost = np.where(keep, shared, apart).sum()
        if cost < lowest:
            cluster, is_shared, lowest = candidate, keep[candidate], cost
        if np.where(keep, 1, size).sum() * launch < lowest / 10:  # There is little left to gain from fewer launches.
            break

    rows = (groups["index_x"].list.len() + groups["targets"].list.len()).to_numpy()
    is_large = (rows > gather_chunk_rows()) | (rows * longest > MAX_GATHERED_FRAMES)
    is_large |= pairs * longest**2 > LAUNCHES_IN_LARGE_GROUP * launch
    alone = cluster.max() + 1 + np.arange(len(groups))
    groups = groups.with_columns(longest=pl.Series(longest), cluster=pl.Series(np.where(is_shared, cluster, alone)))
    in_cluster = pl.Series(is_shared | is_large)
    return groups.filter(in_cluster), groups.filter(~in_cluster)


def group_lengths(accessor: Accessor, groups: pl.DataFrame) -> tuple[np.ndarray, float]:
    """Length of the longest sequence of each group, and mean length of all their sequences."""
    flat = {name: groups[name].explode(empty_as_null=False) for name in ("index_x", "targets")}
    items = pl.concat(flat.values()).unique().sort().to_numpy()
    lengths = np.zeros(int(items[-1]) + 1, dtype=np.int64)
    lengths[items] = accessor.lengths(items.tolist())
    longest = np.zeros(len(groups), dtype=np.int64)
    for name, indices in flat.items():
        sizes = groups[name].list.len().to_numpy().astype(np.int64)
        in_order = lengths[indices.to_numpy()]
        longest = np.maximum(longest, np.maximum.reduceat(in_order, np.cumsum(sizes) - sizes))
    return longest, float(lengths[items].mean())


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


def count_small_groups(
    task: Task, groups: pl.DataFrame, distances_of: Callable[[Pairs], Tensor]
) -> Generator[CellCounts, None, None]:
    """Count the triplets of small groups many at a time, about ``PAIRS_CHUNK`` pairs after the other.

    :param task: The task the groups come from.
    :param groups: Some rows of :py:func:`find_groups`.
    :param distances_of: Returns a new tensor with the distance of each of the given pairs.
    """
    chunk_ids = (groups["pairs"].cum_sum() - 1) // PAIRS_CHUNK
    for chunk in groups.with_columns(__chunk=chunk_ids).partition_by("__chunk", maintain_order=True):
        pairs, triplets = list_pairs(chunk, task.dataset.accessor, is_symmetric=task.is_symmetric)
        distances = distances_of(pairs)
        if torch.isnan(distances).any():
            raise NaNDistanceError
        distances.masked_fill_(pairs.self_pair, float("inf"))
        positions = chunk["__pos"].explode(empty_as_null=False).to_list()
        yield CellCounts(positions, paired_contributions(distances, pairs, len(positions)), triplets)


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
    max_pairs = MAX_PAIRS_COUNTED_TOGETHER.get(accessor.device.type, 0) if constraints is None else 0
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
    :py:func:`.gather_chunk_rows` rows and ``MAX_GATHERED_FRAMES`` frames.
    """
    accessor, distance = reader(task.dataset.accessor, distance)
    max_rows, max_elements = max_score_chunk_rows(), max_lattice_elements()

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


class GroupReducer:
    """Accumulate per-group ABX counts and reduce them to per-cell scores in batched passes.

    For each group the cheap, unavoidable part — the doubled count per B column (:py:func:`grouped_contributions`)
    — is computed eagerly. The per-group segment machinery that turns those counts into per-cell scores (a
    host→device index build plus an ``index_add_`` and a division) is instead amortised over many groups: it runs
    once per :py:func:`.reduction_flush_cols` columns rather than once per group. The counts are exact integers,
    so this is bit-identical to a per-group reduction, but removes the per-group overhead that dominates when
    groups are tiny (``nx ≈ na ≈ 2``), as in the across-speaker task.
    """

    def __init__(self, num_cells: int, *, constrained: bool = False) -> None:
        self.constrained = constrained
        self.scores = torch.full((num_cells,), float("nan"), dtype=torch.float64)  # per-cell score, by position
        self.sizes: list[int | None] = [0] * num_cells
        self._per_b: list[torch.Tensor] = []  # per-group (sum(b_rows),) doubled counts
        self._per_b_valid: list[torch.Tensor] = []  # per-group (sum(b_rows),) valid-triplet counts (constrained)
        self._positions: list[int] = []  # cell position in the DataFrame, one per cell
        self._nb: list[int] = []  # number of B per cell
        self._triplets_per_b: list[int] = []  # number of (x, a) pairs per cell
        self._cols = 0
        self._any_nan: Tensor | None = None
        self._flush_cols = reduction_flush_cols()

    def add(self, group: GroupDistances | CellCounts, *, is_symmetric: bool) -> None:
        """Register a group: keep its per-B counts, record per-cell metadata, flush if full.

        :param group: The group's distances, which are modified in place, or cells that are already counted.
        :param is_symmetric: Whether the group is symmetric (X == A) or not.
        """
        if isinstance(group, CellCounts):
            self.add_counts(group)
            return
        if self.constrained and group.mask is None:
            raise NoConstraintsError
        distances = group.distances
        has_nan = torch.isnan(distances).any()
        self._any_nan = has_nan if self._any_nan is None else self._any_nan | has_nan
        na, nx = group.rows[0], distances.size(0)
        dxa = distances[:, :na]
        if is_symmetric:
            dxa.fill_diagonal_(float("inf"))

        if group.mask is None:
            self._per_b.append(grouped_contributions(dxa, distances[:, na:]))
        else:
            doubled, valid = masked_contributions(dxa, distances[:, na:], group.mask)
            self._per_b.append(doubled)
            self._per_b_valid.append(valid)

        self._positions.extend(group.positions)
        self._nb.extend(group.rows[1:])
        self._triplets_per_b.extend([na * ((na - 1) if is_symmetric else nx)] * len(group.positions))
        self._cols += distances.size(1) - na
        if self._cols >= self._flush_cols:
            self.flush()

    def add_counts(self, counts: CellCounts) -> None:
        """Write the scores and sizes of cells that are already reduced to one count each."""
        scores = 1 - counts.doubled.to(torch.float64) * 0.5 / counts.triplets
        self.scores[torch.tensor(counts.positions)] = scores.cpu()
        for position, size in zip(counts.positions, counts.triplets.tolist(), strict=True):
            self.sizes[position] = size or None  # Constraints may leave no triplet.

    def flush(self) -> None:
        """Reduce all buffered groups in one pass: one ``index_add_`` over the concatenated per-B counts."""
        if not self._per_b:
            return
        if self._any_nan is not None and self._any_nan.item():
            raise NaNDistanceError
        self._any_nan = None
        per_b_all = torch.cat(self._per_b)
        device = per_b_all.device
        n_cells = len(self._positions)
        cell_ids = torch.from_numpy(np.repeat(np.arange(n_cells), self._nb)).to(device)
        doubled = per_b_all.new_zeros(n_cells).index_add_(0, cell_ids, per_b_all)

        if self.constrained:
            valid_all = torch.cat(self._per_b_valid)
            triplets = valid_all.new_zeros(n_cells).index_add_(0, cell_ids, valid_all)
        else:
            triplets = torch.from_numpy(np.multiply(self._nb, self._triplets_per_b, dtype=np.int64)).to(device)
        self.add_counts(CellCounts(self._positions, doubled, triplets))
        self._per_b, self._per_b_valid, self._cols = [], [], 0
        self._positions, self._nb, self._triplets_per_b = [], [], []

    def finalize(self) -> tuple[list[float | None], list[int | None]]:
        """Return the final scores and sizes for each cell, flushing any remaining groups."""
        self.flush()
        values = self.scores.tolist()
        scores = [None if math.isnan(v) else v for v in values] if self.constrained else list(values)
        return scores, self.sizes
