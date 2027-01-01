"""The flat list of every ``(x, target)`` pair of many small groups, to compare or count them at once."""

from dataclasses import dataclass

import polars as pl
import torch
from torch import Tensor

from fastabx.accessor import Accessor

__all__ = []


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
        torch.tensor(accessor.lengths(indices.cpu().numpy()), dtype=torch.int64, device=device)
        for indices in (x, targets)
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
