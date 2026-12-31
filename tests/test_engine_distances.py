"""Tests for ``fastabx.engine.distances``."""

import numpy as np
import pytest
import torch
from torch.testing import assert_close
from torchdtw import dtw_batch

from fastabx import Dataset
from fastabx.distance import distance_function
from fastabx.engine.distances import InverseNorms, distances_between
from fastabx.limits import Limits, Strategy
from tests.engines import angular_dataset, mixed_lengths_dataset


@pytest.mark.parametrize("null", [False, True])
def test_inverse_norms(monkeypatch: pytest.MonkeyPatch, device: torch.device, *, null: bool) -> None:
    monkeypatch.setattr(Limits, "max_gathered_frames", 20)
    accessor = angular_dataset(device, null=null, scale=100).accessor
    items = np.array([7, 3, 40, 12, 5, 21, 30])
    norms = InverseNorms.read(accessor, items)
    assert norms is not None
    assert norms.has_null == null
    batch = accessor.batched(items)
    expected = torch.nan_to_num(1 / batch.data.norm(dim=2), posinf=0)
    assert_close(norms.padded(torch.from_numpy(items).to(device), batch.data.size(1)), expected)


@pytest.mark.parametrize(("scale", "dtype"), [(1e-30, torch.float32), (1e30, torch.float32), (1, torch.float16)])
def test_no_inverse_norms_when_dot_products_are_not_safe(
    device: torch.device, scale: float, dtype: torch.dtype
) -> None:
    accessor = angular_dataset(device, null=True, scale=scale, dtype=dtype).accessor
    assert InverseNorms.read(accessor, np.arange(len(accessor))) is None


@pytest.mark.parametrize("kept_frames", [0, 2**17])
def test_distances_between_keeps_the_order_of_its_inputs(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, kept_frames: int
) -> None:
    monkeypatch.setattr(Limits, "max_kept_frames", kept_frames)
    monkeypatch.setattr(Strategy, "launch_cost", {"cpu": 1, "cuda": 1})
    accessor = mixed_lengths_dataset(device).accessor
    rng = np.random.default_rng(0)
    x, targets = rng.permutation(90)[:20], rng.integers(0, 90, 30)  # The targets may be repeated.
    distance = distance_function("euclidean")
    got = distances_between(accessor, x, targets, distance, alignment=dtw_batch)
    batch_x, batch_targets = accessor.batched(x), accessor.batched(targets)
    cost = distance(batch_x.data, batch_targets.data)
    assert torch.equal(got, dtw_batch(cost, batch_x.sizes, batch_targets.sizes, symmetric=False))


def test_distances_between_nothing_is_rejected(tiny_dataset: Dataset) -> None:
    empty = np.array([], dtype=np.int64)
    with pytest.raises(ValueError, match="nothing to compare"):
        distances_between(tiny_dataset.accessor, empty, empty, distance_function("euclidean"), alignment=dtw_batch)
