"""How distances become scores: count the triplets of each group, and reduce the counts to one score per cell."""

import math
from collections.abc import Callable, Generator
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from torch import Tensor

from fastabx.accessor import Accessor
from fastabx.constraints import ConstraintMask, Constraints, NoConstraintsError
from fastabx.limits import Limits
from fastabx.task import Task
from fastabx.verify import NaNDistanceError, verify_no_nan_distance

__all__ = []


def constraint_mask(task: Task, constraints: Constraints | None) -> ConstraintMask | None:
    """Evaluate the constraints on the labels of the task, if there are any."""
    if constraints is None:
        return None
    device = task.dataset.accessor.device
    return ConstraintMask(task.dataset.labels, constraints, is_symmetric=task.is_symmetric, device=device)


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


def grouped_contributions(dxa: Tensor, dxb_all: Tensor) -> Tensor:
    """Per-B-column ABX count of a group, **doubled** so that it is an exact integer.

    Each ``(x, a, b)`` triplet counts 2 when X is closer to A than to B, 1 on a tie and 0 otherwise, which is twice
    ``0.5 * (1 - sign(dxa - dxb))``. Each X row of ``dxa`` is sorted once and every B is located in it by binary
    search, in ``O(nx (na + nb) log na)`` time and ``O(nx nb)`` memory, instead of materialising every triplet.
    With constraints, see :py:func:`masked_contributions`.

    :param dxa: The shared ``(nx, na)`` X-to-A distance (diagonal already set to infinity for symmetric cells).
    :param dxb_all: The concatenation of every cell's B columns, ``(nx, sum(b_rows))``.
    :returns: A 1D ``(dxb_all.size(1),)`` int64 tensor of doubled counts.
    """
    if dxa.dtype in {torch.float16, torch.bfloat16}:  # Widening is exact and keeps every comparison unchanged.
        dxa, dxb_all = dxa.float(), dxb_all.float()
    sorted_dxa = dxa.sort(dim=1).values
    dxb_all = dxb_all.contiguous()
    closer = torch.searchsorted(sorted_dxa, dxb_all, side="left")  # number of A with dxa < dxb
    closer_or_tied = torch.searchsorted(sorted_dxa, dxb_all, side="right")  # number of A with dxa <= dxb
    return (closer + closer_or_tied).sum(dim=0)


def masked_contributions(dxa: Tensor, dxb_all: Tensor, mask: Tensor | GroupMask) -> tuple[Tensor, Tensor]:
    """Doubled per-B-column ABX counts over the valid triplets only, and the number of valid triplets per column.

    The triplets are compared in chunks of B columns of at most ``Limits.constrained_count_chunk`` triplets, and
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
    step = max(1, Limits.constrained_count_chunk // (nx * na))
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


def count_small_groups(
    task: Task, groups: pl.DataFrame, distances_of: Callable[[Pairs], Tensor]
) -> Generator[CellCounts, None, None]:
    """Count the triplets of small groups many at a time, about ``Limits.pairs_chunk`` pairs after the other.

    :param task: The task the groups come from.
    :param groups: Some rows of :py:func:`find_groups`.
    :param distances_of: Returns a new tensor with the distance of each of the given pairs.
    """
    chunk_ids = (groups["pairs"].cum_sum() - 1) // Limits.pairs_chunk
    for chunk in groups.with_columns(__chunk=chunk_ids).partition_by("__chunk", maintain_order=True):
        pairs, triplets = list_pairs(chunk, task.dataset.accessor, is_symmetric=task.is_symmetric)
        distances = distances_of(pairs)
        verify_no_nan_distance(distances)
        distances.masked_fill_(pairs.self_pair, float("inf"))
        positions = chunk["__pos"].explode(empty_as_null=False).to_list()
        yield CellCounts(positions, paired_contributions(distances, pairs, len(positions)), triplets)


class GroupReducer:
    """Accumulate per-group ABX counts and reduce them to per-cell scores in batched passes.

    For each group the cheap, unavoidable part — the doubled count per B column (:py:func:`grouped_contributions`)
    — is computed eagerly. The per-group segment machinery that turns those counts into per-cell scores (a
    host→device index build plus an ``index_add_`` and a division) is instead amortised over many groups: it runs
    once per ``Limits.reduction_flush_cols`` columns rather than once per group. The counts are exact integers,
    so this is bit-identical to a per-group reduction, but removes the per-group overhead that dominates when
    groups are tiny (``nx ≈ na ≈ 2``), as in the across-speaker task.
    """

    def __init__(self, num_cells: int, *, is_symmetric: bool, constrained: bool = False) -> None:
        self.is_symmetric = is_symmetric  # Whether X and A are the same set, in every group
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
        self._flush_cols = Limits.reduction_flush_cols

    def add(self, group: GroupDistances | CellCounts) -> None:
        """Register a group: keep its per-B counts, record per-cell metadata, flush if full.

        :param group: The group's distances, which are modified in place, or cells that are already counted.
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
        if self.is_symmetric:
            dxa.fill_diagonal_(float("inf"))

        if group.mask is None:
            self._per_b.append(grouped_contributions(dxa, distances[:, na:]))
        else:
            doubled, valid = masked_contributions(dxa, distances[:, na:], group.mask)
            self._per_b.append(doubled)
            self._per_b_valid.append(valid)

        self._positions.extend(group.positions)
        self._nb.extend(group.rows[1:])
        self._triplets_per_b.extend([na * ((na - 1) if self.is_symmetric else nx)] * len(group.positions))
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
        scores = [None if math.isnan(v) else v for v in values] if self.constrained else values
        return scores, self.sizes
