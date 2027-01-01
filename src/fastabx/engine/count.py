"""How distances become scores: count the triplets of each group, and reduce the counts to one score per cell."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from fastabx.constraints import ConstraintMask, Constraints, InvalidConstraintsError
from fastabx.engine.pairs import Pairs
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
    :param index_x: The datapoint index of each X.
    :param targets: The datapoint index of each target.
    :param mask: The optional constraints of the group, evaluated on its ``(nx, na, sum(nb))`` triplets one block of B
        columns at a time. ``None`` when scoring without constraints.
    """

    distances: Tensor
    rows: list[int]
    positions: list[int]
    index_x: Sequence[int]
    targets: Sequence[int]
    mask: GroupMask | None = None


@dataclass(frozen=True, slots=True)
class PairDistances:
    """The distances of many small groups at once, as a flat list of pairs.

    :param distances: The distance of each pair.
    :param pairs: The pairs, whose cells are numbered in the order of ``positions``.
    :param positions: The position of each cell in the task's ``cells`` DataFrame.
    :param triplets: The number of triplets of each cell.
    """

    distances: Tensor
    pairs: Pairs
    positions: list[int]
    triplets: Tensor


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


@dataclass(frozen=True, slots=True)
class PairRanks:
    """Where each B falls among the A of its row, once they are sorted by distance to X.

    The A of all the rows are in a single list, one row after the other. The other positions are bounds in this list:
    the A that are closer to X than a given B are the ones in ``[start, closer[``.

    :param a: The pair of each A, in the order of the list.
    :param b: The pair of each B.
    :param start: Where the A of the row of each B start.
    :param closer: Where the A that are closer to X than this B stop.
    :param closer_or_tied: Where the A that are at most as far from X as this B stop.
    :param stop: Where the A of the row stop.
    """

    a: Tensor
    b: Tensor
    start: Tensor
    closer: Tensor
    closer_or_tied: Tensor
    stop: Tensor


def rank_pairs(distances: Tensor, pairs: Pairs) -> PairRanks:
    """Rank the B of every row among its A.

    All the pairs are sorted by row, and by distance within a row. The ranks are then read from the running count of A,
    at both ends of each run of equal distances.
    """
    order = distances.argsort(stable=True)
    order = order[pairs.row[order].argsort(stable=True)]
    distance, row, is_a = distances[order], pairs.row[order], pairs.cell[order] < 0
    new_row = torch.ones_like(row, dtype=torch.bool)
    new_row[1:] = row[1:] != row[:-1]
    new_run = new_row.clone()
    new_run[1:] |= distance[1:] != distance[:-1]

    a_up_to = torch.zeros(len(order) + 1, dtype=torch.int64, device=order.device)  # Number of A before each pair.
    a_up_to[1:] = is_a.cumsum(0)
    at_b = (~is_a).nonzero().squeeze(1)

    def bounds(is_new: Tensor) -> tuple[Tensor, Tensor]:
        """Count the A before the first pair, and up to the last one, of the segment of each B."""
        edges = a_up_to[torch.cat([is_new.nonzero().squeeze(1), at_b.new_tensor([len(order)])])]
        segment = is_new.cumsum(0)[at_b]
        return edges[segment - 1], edges[segment]

    (start, stop), (closer, closer_or_tied) = bounds(new_row), bounds(new_run)
    return PairRanks(order[is_a], order[at_b], start, closer, closer_or_tied, stop)


def paired_contributions(distances: Tensor, pairs: Pairs, num_cells: int) -> Tensor:
    """Doubled ABX count of each cell, as in :py:func:`grouped_contributions`, for the pairs of many groups at once."""
    ranks = rank_pairs(distances, pairs)
    doubled = ranks.closer + ranks.closer_or_tied - 2 * ranks.start
    return doubled.new_zeros(num_cells).index_add_(0, pairs.cell[ranks.b], doubled)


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

    def add(self, group: GroupDistances | PairDistances) -> None:
        """Register a group: keep its per-B counts, record per-cell metadata, flush if full.

        The small groups that are listed together are numerous enough to be reduced right away.

        :param group: The distances of a group, or of many small ones. They are modified in place.
        """
        if isinstance(group, PairDistances):
            verify_no_nan_distance(group.distances)
            group.distances.masked_fill_(group.pairs.self_pair, float("inf"))
            doubled = paired_contributions(group.distances, group.pairs, len(group.positions))
            self.add_counts(CellCounts(group.positions, doubled, group.triplets))
            return
        if self.constrained and group.mask is None:
            raise InvalidConstraintsError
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
