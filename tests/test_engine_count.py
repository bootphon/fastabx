"""Tests for ``fastabx.engine.count``."""

from functools import partial
from itertools import chain

import pytest
import torch
from torch.testing import assert_close
from torchdtw import dtw_batch

from fastabx import Task
from fastabx.distance import distance_function
from fastabx.engine.count import GroupDistances, GroupReducer, grouped_contributions, masked_contributions
from fastabx.engine.distances import gathered_distances, matrix_distances
from fastabx.engine.plan import share_groups, split_groups
from fastabx.score import score_task
from tests.engines import dataset_for_distance


def test_grouped_contributions_unmasked_vs_all_true_mask() -> None:
    rng = torch.Generator().manual_seed(0)
    nx, na, nb = 4, 5, 6
    dxa = torch.randn(nx, na, generator=rng)
    dxb = torch.randn(nx, nb, generator=rng)
    mask = torch.ones(nx, na, nb)
    unmasked = grouped_contributions(dxa, dxb)
    masked = masked_contributions(dxa, dxb, mask)[0]
    assert_close(unmasked, masked)


def test_grouped_contributions_all_zero_mask_yields_zero() -> None:
    rng = torch.Generator().manual_seed(1)
    nx, na, nb = 3, 4, 5
    dxa = torch.randn(nx, na, generator=rng)
    dxb = torch.randn(nx, nb, generator=rng)
    mask = torch.zeros(nx, na, nb)
    masked = masked_contributions(dxa, dxb, mask)[0]
    assert torch.all(masked == 0)


def test_grouped_contributions_partial_mask_matches_hand_computed() -> None:
    """With a partial mask the per-B sum must equal a loop over the True triplets."""
    keep_prob = 0.4
    rng = torch.Generator().manual_seed(2)
    nx, na, nb = 4, 3, 5
    dxa = torch.randn(nx, na, generator=rng)
    dxb = torch.randn(nx, nb, generator=rng)
    mask = (torch.rand(nx, na, nb, generator=rng) > keep_prob).to(dxa.dtype)
    got = masked_contributions(dxa, dxb, mask)[0]
    # Hand-compute: per b column, sum 0.5*(1 - sign(dxa - dxb)) * mask over (nx, na).
    expected = torch.zeros(nb)
    for ib in range(nb):
        for ix in range(nx):
            for ia in range(na):
                if mask[ix, ia, ib] > 0:
                    diff = dxa[ix, ia] - dxb[ix, ib]
                    sign = 0.0 if diff == 0 else (1.0 if diff > 0 else -1.0)
                    expected[ib] += 0.5 * (1 - sign)
    torch.testing.assert_close(got * 0.5, expected)  # Counts are doubled to stay exact integers.


def test_group_reducer_finalize_flushes_remainder() -> None:
    dataset = dataset_for_distance("euclidean")
    task = Task(dataset, on="phone", by=["context"], across=["speaker"])
    reducer = GroupReducer(len(task), is_symmetric=task.is_symmetric)
    distance = partial(distance_function("euclidean"))  # Not a built-in distance: the pairs are not listed.
    clusters, single = share_groups(task, split_groups(task, distance)[1])
    for part in chain(
        matrix_distances(task, clusters, distance, alignment=dtw_batch),
        gathered_distances(task, single, distance, alignment=dtw_batch),
    ):
        reducer.add(part)
    # Don't flush manually — finalize() must do it.
    scores, sizes = reducer.finalize()
    expected_scores, expected_sizes = score_task(task, distance, alignment=dtw_batch)
    assert scores == expected_scores
    assert sizes == expected_sizes


def test_group_reducer_constrained_without_mask_raises() -> None:
    """A constrained reducer receiving a group with no mask must raise InvalidConstraintsError."""
    from fastabx.constraints import InvalidConstraintsError

    reducer = GroupReducer(num_cells=1, is_symmetric=False, constrained=True)
    with pytest.raises(InvalidConstraintsError):
        reducer.add(GroupDistances(torch.zeros(2, 3), rows=[2, 1], positions=[0], index_x=[0, 1], targets=[2, 3, 4]))
