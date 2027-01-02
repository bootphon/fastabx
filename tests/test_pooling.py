"""Tests for ``fastabx.pooling``."""

from itertools import starmap
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from fastabx import Dataset, Score, Task
from fastabx.accessor import ArrayLike, Batch, InMemoryAccessor
from fastabx.limits import Limits
from fastabx.pooling import (
    PooledDataset,
    PoolingName,
    hamming_pooling,
    pool_dataset,
    pooling_function,
)
from tests.conftest import accessor_data, in_memory


def test_pooling_function_mean_and_hamming() -> None:
    x = torch.arange(12, dtype=torch.float32).view(1, 4, 3)
    mean_fn = pooling_function("mean")
    out_mean = mean_fn(x)
    assert out_mean.shape == (1, 3)
    torch.testing.assert_close(out_mean, x.mean(dim=1))

    hamming_fn = pooling_function("hamming")
    out_hamming = hamming_fn(x)
    assert out_hamming.shape == (1, 3)


def test_pooling_function_unknown_raises() -> None:
    with pytest.raises(ValueError, match=r"'bogus'\. Choose mean or hamming"):
        pooling_function("bogus")  # ty: ignore[invalid-argument-type]


def test_hamming_window_matches_manual() -> None:
    x = torch.arange(8, dtype=torch.float32).view(1, 4, 2)
    window = torch.hamming_window(4, periodic=False)
    expected = (window @ x[0]) / window.sum()
    torch.testing.assert_close(hamming_pooling(x)[0], expected)


def test_hamming_pooling_is_symmetric() -> None:
    """The window must weight the first and the last frame equally.

    The periodic window (the default of ``torch.hamming_window``) does not: it attenuates the leading
    boundary but leaves the trailing one nearly untouched, which would make the pooled vector depend on
    the direction of the sequence.
    """
    for length in (2, 3, 4, 5, 8):
        x = torch.zeros(1, length, 1)
        x[0, 0, 0] = 1.0
        torch.testing.assert_close(hamming_pooling(x), hamming_pooling(x.flip(1)))


def test_hamming_pooling_downweights_both_boundaries() -> None:
    """A frame at either end must count for less than one in the middle."""
    length = 5
    pooled = []
    for position in range(length):
        x = torch.zeros(1, length, 1)
        x[0, position, 0] = 1.0
        pooled.append(hamming_pooling(x).item())
    assert pooled[0] < pooled[1] < pooled[2]
    assert pooled[-1] < pooled[-2] < pooled[2]


def test_pooling_returns_pooled_dataset(device: torch.device) -> None:
    rng = np.random.default_rng(0)
    n, length, d = 4, 3, 5
    data = torch.from_numpy(rng.standard_normal((n * length, d)).astype(np.float32))
    indices = {i: (i * length, (i + 1) * length) for i in range(n)}
    import polars as pl

    dataset = Dataset(
        labels=pl.DataFrame({"phone": ["a", "b", "c", "d"]}),
        accessor=InMemoryAccessor(indices, data, device),
    )
    pooled = pool_dataset(dataset, "mean")
    assert isinstance(pooled, PooledDataset)
    assert pooled.pooling == "mean"
    # Each item now has time dim 1.
    for item in in_memory(pooled):
        assert item.shape[0] == 1
    assert "mean" in repr(pooled)


def test_pooling_mean_of_constant_sequence(device: torch.device) -> None:
    n, length, d = 2, 4, 3
    data = torch.ones(n * length, d)
    indices = {i: (i * length, (i + 1) * length) for i in range(n)}
    import polars as pl

    dataset = Dataset(
        labels=pl.DataFrame({"phone": ["a", "b"]}),
        accessor=InMemoryAccessor(indices, data, device),
    )
    pooled = pool_dataset(dataset, "mean")
    for item in in_memory(pooled):
        torch.testing.assert_close(item.squeeze(0), torch.ones(d, device=device))


def test_pooling_is_the_same_after_an_angular_score(tiny_dataset: Dataset) -> None:
    before = pool_dataset(tiny_dataset, "mean")
    Score(Task(tiny_dataset, on="phone", by=["speaker"]), "angular")
    after = pool_dataset(tiny_dataset, "mean")
    assert all(starmap(torch.equal, zip(in_memory(before), in_memory(after), strict=True)))


@pytest.mark.parametrize("files", [("a", "a", "z"), ("z", "z", "a"), ("z", "a", "z")])
@pytest.mark.parametrize("pooling", ["mean", "hamming"])
def test_timestamp_loading_pooling_preserves_label_order(
    tmp_path: Path, files: tuple[str, ...], pooling: PoolingName, device: torch.device
) -> None:
    """File sorting during loading must not change which features belong to a label row."""
    item = tmp_path / "data.item"
    item.write_text("#file onset offset phone\n" + "".join(f"{file} 0.0 1.0 p{i}\n" for i, file in enumerate(files)))
    features, times = tmp_path / "features", tmp_path / "times"
    features.mkdir()
    times.mkdir()
    for file, value in (("a", 1.0), ("z", 9.0)):
        torch.save(torch.full((2, 1), value), features / f"{file}.pt")
        torch.save(torch.tensor([0.0, 1.0]), times / f"{file}.pt")
    dataset = Dataset.from_item_with_times(item, features, times, device=device, progress=False)
    pooled = pool_dataset(dataset, pooling)
    assert pooled.labels.equals(dataset.labels)
    for i, file in enumerate(files):
        expected = torch.tensor([[1.0 if file == "a" else 9.0]], device=device)
        torch.testing.assert_close(in_memory(pooled)[i], expected)
        torch.testing.assert_close(list(in_memory(dataset))[i], in_memory(dataset)[i])


@pytest.mark.parametrize("pooling", ["mean", "hamming"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("dim", [1, 3, 64])
def test_batched_pooling_matches_pooling_each_item(
    monkeypatch: pytest.MonkeyPatch, pooling: PoolingName, dtype: torch.dtype, dim: int, device: torch.device
) -> None:
    """Items of mixed lengths, pooled by chunked buckets of equal length, come back in order.

    Not bit-identical: depending on the device and the BLAS kernels, the batched hamming product rounds differently.
    """
    monkeypatch.setenv("FASTABX_GATHER_CHUNK_ROWS", "3")  # Also split the buckets of equal length.
    generator = torch.Generator().manual_seed(dim)
    lengths = [1 + (7 * i) % 5 for i in range(20)]
    items = [torch.randn(length, dim, generator=generator).to(device, dtype) for length in lengths]
    ends = torch.tensor(lengths).cumsum(0).tolist()
    indices = {i: (end - length, end) for i, (end, length) in enumerate(zip(ends, lengths, strict=True))}
    accessor = InMemoryAccessor(indices, torch.cat(items), device)
    pooled = pool_dataset(Dataset(pl.DataFrame({"i": range(20)}), accessor), pooling)
    expected = torch.cat([pooling_function(pooling)(x[None]) for x in items])
    torch.testing.assert_close(torch.cat(list(in_memory(pooled))), expected, atol=4 * torch.finfo(dtype).eps, rtol=0)


def test_pooling_reads_a_bounded_number_of_frames(monkeypatch: pytest.MonkeyPatch, device: torch.device) -> None:
    """Long items are read a few at a time, and one by one if a single one is over the limit."""
    shapes = []

    class RecordingAccessor(InMemoryAccessor):
        def batched(self, indices: ArrayLike) -> Batch:
            batch = super().batched(indices)
            shapes.append(tuple(batch.data.shape[:2]))
            return batch

    monkeypatch.setattr(Limits, "max_gathered_frames", 12)
    lengths = [1] * 15 + [5] * 5 + [20] * 2
    ends = np.cumsum(lengths).tolist()
    indices = {i: (end - length, end) for i, (end, length) in enumerate(zip(ends, lengths, strict=True))}
    accessor = RecordingAccessor(indices, torch.arange(ends[-1], dtype=torch.float32)[:, None], device)
    pooled = pool_dataset(Dataset(pl.DataFrame({"i": range(len(lengths))}), accessor), "mean")
    assert shapes == [(12, 1), (3, 1), (2, 5), (2, 5), (1, 5), (1, 20), (1, 20)]
    expected = [(start + end - 1) / 2 for start, end in indices.values()]
    assert accessor_data(pooled).squeeze(1).tolist() == expected
