"""Pooling utilities."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from fastabx.accessor import InMemoryAccessor, single_frame_indices
from fastabx.dataset import Dataset
from fastabx.limits import Limits
from fastabx.verify import verify_continuous_dtype

__all__ = ["PooledDataset", "PoolingName", "pool_dataset"]

type PoolingName = Literal["mean", "hamming"]


def mean_pooling(data: torch.Tensor) -> torch.Tensor:
    """Average the frames of a ``(n, length, dim)`` batch of sequences that all have the same length."""
    return data.mean(dim=1)


def hamming_pooling(data: torch.Tensor) -> torch.Tensor:
    """Average the frames of a batch as in :py:func:`mean_pooling`, weighted by the symmetric hamming window."""
    window = torch.hamming_window(data.size(1), periodic=False, device=data.device, dtype=data.dtype)
    return (window @ data) / window.sum()


def pooling_function(name: PoolingName) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the corresponding pooling function."""
    match name:
        case "mean":
            return mean_pooling
        case "hamming":
            return hamming_pooling
        case _:
            msg = f"Unknown pooling: {name!r}. Choose mean or hamming."
            raise ValueError(msg)


@dataclass(eq=False)
class PooledDataset(Dataset):
    """Dataset whose items have been pooled into a single frame each. Built by :py:func:`pool_dataset`."""

    pooling: PoolingName

    def __repr__(self) -> str:
        return f"labels:\n{self.labels!r}\naccessor: {self.accessor!r}\npooling: {self.pooling}"


def pool_dataset(dataset: Dataset, pooling_name: PoolingName) -> PooledDataset:
    """Pool the :py:class:`.Dataset` using the pooling method given by ``pooling_name``.

    The pooled dataset is a new one, with data stored in memory on the same device as ``dataset``. The items are
    pooled by batches of equal length, read with ``accessor.batched`` in chunks of at most
    ``FASTABX_GATHER_CHUNK_ROWS`` items (see :ref:`perf-env`) and 32768 frames.

    :param dataset: The dataset to pool.
    :param pooling_name: The pooling method, either "mean" or "hamming".
    """
    pool = pooling_function(pooling_name)
    source = dataset.accessor
    num_items = len(source)
    lengths = source.lengths(np.arange(num_items))
    order = np.argsort(lengths, kind="stable")
    same_length = np.split(order, np.flatnonzero(np.diff(lengths[order])) + 1)
    data = None
    for bucket in same_length:
        max_rows = min(Limits.gather_chunk_rows, max(1, Limits.max_gathered_frames // int(lengths[bucket[0]])))
        for start in range(0, len(bucket), max_rows):
            rows = bucket[start : start + max_rows]
            batch = source.batched(rows)
            verify_continuous_dtype(batch.data)
            pooled = pool(batch.data)
            if data is None:
                data = pooled.new_empty((num_items, pooled.size(1)))
            data[torch.from_numpy(rows).to(data.device)] = pooled
    accessor = InMemoryAccessor(single_frame_indices(num_items), data, source.device)  # ty: ignore[invalid-argument-type]
    return PooledDataset(pooling=pooling_name, labels=dataset.labels, accessor=accessor)
