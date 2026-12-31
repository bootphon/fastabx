"""Ways of running the scoring engine, and datasets to run it on."""

import numpy as np
import polars as pl
import pytest
import torch

from fastabx import Dataset, InMemoryAccessor
from fastabx.distance import DistanceName
from fastabx.limits import Strategy

ONE_BY_ONE = {"cpu": 0, "cuda": 0}
MANY_AT_A_TIME = {"cpu": 2**60, "cuda": 2**60}

ENGINES = ["gathered", "blocks", "sliced", "listed", "many"]


def use_engine(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Choose how the groups are scored, whatever would be the fastest.

    ``gathered``: one by one, read together. ``blocks``: one by one, each read by blocks of similar lengths. ``sliced``
    and ``listed``: from a matrix shared by several groups, that are counted one by one or together. ``many``: from a
    list of pairs, for the unconstrained groups with a built-in distance.
    """
    monkeypatch.setattr(Strategy, "max_pairs_in_small_group", MANY_AT_A_TIME if name == "many" else ONE_BY_ONE)
    monkeypatch.setattr(Strategy, "max_pairs_counted_together", MANY_AT_A_TIME if name == "listed" else ONE_BY_ONE)
    launch = 0 if name == "blocks" else 2**40  # A free launch is never worth sharing, a costly one always is.
    monkeypatch.setattr(Strategy, "launch_cost", {"cpu": launch, "cuda": launch})
    monkeypatch.setattr(Strategy, "launches_per_cluster", 1)
    monkeypatch.setattr(Strategy, "max_waste", 2**20)
    if name == "gathered":
        monkeypatch.setattr("fastabx.engine.plan.condition_columns", lambda _: [])


def normalize_for_distance(features: np.ndarray, distance: DistanceName) -> np.ndarray:
    if distance == "kl_symmetric":
        f = np.abs(features) + 0.1
        return (f / f.sum(1, keepdims=True)).astype(np.float32)
    if distance == "identical":
        return (np.arange(features.shape[0]) % 3).reshape(-1, 1).astype(np.float32)
    return features.astype(np.float32)


def dataset_for_distance(distance: DistanceName, *, with_across: bool = True) -> Dataset:
    rng = np.random.default_rng(123)
    n, d = 36, 5
    features = rng.standard_normal((n, d)).astype(np.float32)
    features = normalize_for_distance(features, distance)
    phones: list[object] = ["a", "b", "c"] * 12
    speakers: list[object] = (["s1"] * 12) + (["s2"] * 12) + (["s3"] * 12)
    contexts: list[object] = ["c1", "c2"] * 18
    labels: dict[str, list[object]] = {"phone": phones, "speaker": speakers, "context": contexts}
    if not with_across:
        labels.pop("speaker")
    return Dataset.from_numpy(features, labels)


def sequence_dataset(distance: DistanceName, device: torch.device) -> Dataset:
    """Variable-length sequences, with several items per (phone, context) so that DTW is exercised."""
    rng = np.random.default_rng(11)
    phones, speakers, contexts, pieces, indices, cursor = [], [], [], [], {}, 0
    for i in range(48):
        length = int(rng.integers(2, 7))
        phones.append("abc"[i % 3])
        speakers.append(f"s{(i // 6) % 2}")
        contexts.append(f"c{(i // 3) % 2}")
        pieces.append(normalize_for_distance(rng.standard_normal((length, 4)), distance))
        indices[i] = (cursor, cursor + length)
        cursor += length
    labels = pl.DataFrame({"phone": phones, "speaker": speakers, "context": contexts})
    return Dataset(labels, InMemoryAccessor(indices, torch.from_numpy(np.concatenate(pieces)), device))


def angular_dataset(
    device: torch.device, *, null: bool, scale: float = 1.0, dtype: torch.dtype = torch.float32
) -> Dataset:
    """Sequences with other norms than the ones of ``sequence_dataset``, and possibly null frames."""
    dataset = sequence_dataset("angular", device)
    assert isinstance(dataset.accessor, InMemoryAccessor)
    data = dataset.accessor.data.double()
    if null:
        data[::5] = 0
    data[::2] *= scale
    accessor = InMemoryAccessor(dataset.accessor.indices, data.to(dtype), device)
    return Dataset(dataset.labels, accessor)


def mixed_lengths_dataset(device: torch.device) -> Dataset:
    """Return items of 1 to 12 frames, in unbalanced phones, contexts and speakers."""
    rng = np.random.default_rng(8)
    lengths = rng.integers(1, 13, 90)
    ends = lengths.cumsum()
    indices = {i: (int(end - length), int(end)) for i, (length, end) in enumerate(zip(lengths, ends, strict=True))}
    labels = {
        "phone": rng.choice(["a", "b", "c", "d"], 90, p=[0.4, 0.3, 0.2, 0.1]).tolist(),
        "context": rng.choice(["c1", "c2"], 90).tolist(),
        "speaker": rng.choice(["s1", "s2", "s3"], 90).tolist(),
    }
    features = torch.from_numpy(rng.standard_normal((int(ends[-1]), 3)).astype(np.float32))
    return Dataset(pl.DataFrame(labels), InMemoryAccessor(indices, features, device))
