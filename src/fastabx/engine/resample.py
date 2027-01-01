"""Count the triplets of every bootstrap replicate, from the same distances as the point estimate."""

from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor

from fastabx.engine.count import GroupDistances, GroupMask, PairDistances, rank_pairs
from fastabx.limits import Limits

__all__ = []

# Returns the doubled ABX count and the number of triplets of each cell, in some of the replicates. Both are
# ``(replicates, cells)`` tensors, given the ``(replicates, datapoints)`` weights.
type Counter = Callable[[Tensor], tuple[Tensor, Tensor]]


def contract(values: Tensor, wx: Tensor, wa: Tensor) -> Tensor:
    """Sum a ``(nx, na, nb)`` tensor over X and A, each ``(x, a)`` being counted ``wx[r, x] * wa[r, a]`` times.

    :returns: A ``(replicates, nb)`` tensor.
    """
    nx, na, nb = values.size()
    over_x = (wx @ values.view(nx, -1)).view(-1, na, nb)
    return (wa.unsqueeze(1) @ over_x).squeeze(1)


def weighted_contributions(
    dxa: Tensor, dxb_all: Tensor, wx: Tensor, wa: Tensor, mask: GroupMask | None = None
) -> tuple[Tensor, Tensor | None]:
    """Doubled ABX count of each B column in every replicate, and with constraints the number of valid ``(x, a)``.

    This is :py:func:`.grouped_contributions` or :py:func:`.masked_contributions` with every ``(x, a)`` counted
    ``wx[r, x] * wa[r, a]`` times. The product of matrices is faster here than sorting the A of each row: the order of
    the A is the same in all the replicates, but not their cumulative weights. The B are processed in chunks, so that
    no intermediate result has more than ``Limits.bootstrap_chunk_elems`` elements.

    :param dxa: The ``(nx, na)`` X-to-A distances (diagonal already set to infinity for symmetric cells).
    :param dxb_all: The concatenation of every cell's B columns, ``(nx, sum(b_rows))``.
    :param wx: The ``(replicates, nx)`` weights of X.
    :param wa: The ``(replicates, na)`` weights of A.
    :param mask: The constraints of the group, if any.
    :returns: Two ``(replicates, sum(b_rows))`` tensors. The second one is ``None`` without constraints.
    """
    (nx, na), total = dxa.size(), dxb_all.size(1)
    doubled, valid_counts = [], []
    step = max(1, Limits.bootstrap_chunk_elems // (na * max(nx, len(wx))))
    dxa = dxa.unsqueeze(2)
    for start in range(0, total, step):
        end = min(start + step, total)
        dxb = dxb_all[:, None, start:end]
        counts = (dxa < dxb).to(wx.dtype) + (dxa <= dxb)
        if mask is not None:
            valid = mask.block(start, end).to(wx.dtype)
            counts *= valid
            valid_counts.append(contract(valid, wx, wa))
        doubled.append(contract(counts, wx, wa))
    return torch.cat(doubled, 1), torch.cat(valid_counts, 1) if valid_counts else None


def group_counter(group: GroupDistances, *, is_symmetric: bool) -> Counter:
    """Count the replicates of a group of cells that share the same X and A."""
    distances, na = group.distances, group.rows[0]
    index_x, targets = (
        torch.tensor(index, dtype=torch.int64, device=distances.device) for index in (group.index_x, group.targets)
    )
    cell = torch.from_numpy(np.repeat(np.arange(len(group.positions)), group.rows[1:])).to(distances.device)

    def count(weights: Tensor) -> tuple[Tensor, Tensor]:
        wx, wt = weights[:, index_x].float(), weights[:, targets].float()
        wa, wb = wt[:, :na], wt[:, na:]
        doubled, valid = weighted_contributions(distances[:, :na], distances[:, na:], wx, wa, group.mask)
        if valid is None:
            # The drawn (x, a), without the ones where X is A.
            excluded = wx.square().sum(1, keepdim=True) if is_symmetric else 0
            valid = wx.sum(1, keepdim=True) * wa.sum(1, keepdim=True) - excluded
        counts = torch.zeros(len(weights), len(group.positions), dtype=torch.float64, device=distances.device)
        per_b, triplets_per_b = (doubled * wb).to(counts.dtype), (valid * wb).to(counts.dtype)
        return counts.index_add(1, cell, per_b), counts.index_add(1, cell, triplets_per_b)

    return count


def pairs_counter(group: PairDistances) -> Counter:
    """Count the replicates of many small groups at once: :py:func:`.paired_contributions`, with weights.

    The number of A that are closer to X than B is replaced by their total weight, read from a cumulative sum.
    """
    pairs = group.pairs
    ranks = rank_pairs(group.distances, pairs)
    a, is_drawn = pairs.target[ranks.a], ~pairs.self_pair[ranks.a]
    x, b, cell = pairs.x[ranks.b], pairs.target[ranks.b], pairs.cell[ranks.b]

    def count(weights: Tensor) -> tuple[Tensor, Tensor]:
        weight_up_to = torch.zeros(len(weights), len(a) + 1, dtype=torch.int32, device=weights.device)
        weight_up_to[:, 1:] = (weights[:, a] * is_drawn).cumsum(1, dtype=torch.int32)
        start, closer, closer_or_tied, stop = (
            weight_up_to[:, ends] for ends in (ranks.start, ranks.closer, ranks.closer_or_tied, ranks.stop)
        )
        weight = weights[:, x].long() * weights[:, b]
        counts = weight.new_zeros(len(weights), len(group.positions))
        return (
            counts.index_add(1, cell, weight * (closer + closer_or_tied - 2 * start)),
            counts.index_add(1, cell, weight * (stop - start)),
        )

    return count


class BootstrapReducer:
    """Score every cell in each bootstrap replicate, from the same parts as :py:class:`.GroupReducer`.

    :param num_cells: The number of cells of the task.
    :param weights: The ``(replicates, datapoints)`` weights, from :py:func:`.draw_weights`, on the device of the
        distances.
    :param is_symmetric: Whether X and A are the same set, in every group.
    """

    def __init__(self, num_cells: int, weights: Tensor, *, is_symmetric: bool) -> None:
        self.weights = weights
        self.is_symmetric = is_symmetric
        self.scores = np.full((num_cells, len(weights)), np.nan)
        self.sizes = np.full((num_cells, len(weights)), np.nan)

    def add(self, group: GroupDistances | PairDistances) -> None:
        """Count a group in every replicate. :py:meth:`.GroupReducer.add` must have been called on it before."""
        if isinstance(group, PairDistances):
            count, width = pairs_counter(group), len(group.distances)
        else:
            count, width = group_counter(group, is_symmetric=self.is_symmetric), group.distances.size(1)
        step = max(1, Limits.bootstrap_chunk_elems // width)
        for start in range(0, len(self.weights), step):
            doubled, triplets = count(self.weights[start : start + step])
            sizes = torch.where(triplets > 0, triplets, torch.nan).double()
            scores = 1 - doubled * 0.5 / sizes
            self.scores[group.positions, start : start + step] = scores.T.cpu().numpy()
            self.sizes[group.positions, start : start + step] = sizes.T.cpu().numpy()
