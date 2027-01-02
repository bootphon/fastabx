"""Pooling utilities."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch

from fastabx.accessor import InMemoryAccessor
from fastabx.dataset import Dataset

__all__ = ["PooledDataset", "PoolingName", "pool_dataset"]

type PoolingName = Literal["mean", "hamming"]


def hamming_pooling(x: torch.Tensor) -> torch.Tensor:
    """Apply the symmetric hamming window on the input Tensor."""
    window = torch.hamming_window(x.size(0), periodic=False, device=x.device, dtype=x.dtype)
    return (window @ x) / window.sum()


def pooling_function(name: PoolingName) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the corresponding pooling function."""
    match name:
        case "mean":
            return partial(torch.mean, dim=0)
        case "hamming":
            return hamming_pooling
        case _:
            msg = f"Unknown pooling: {name!r}. Choose mean or hamming."
            raise ValueError(msg)


@dataclass(eq=False)
class PooledDataset(Dataset):
    """Pooled dataset."""

    pooling: PoolingName

    def __repr__(self) -> str:
        return f"labels:\n{self.labels!r}\naccessor: {self.accessor!r}\npooling: {self.pooling}"


def pool_dataset(dataset: Dataset, pooling_name: PoolingName) -> PooledDataset:
    """Pool the :py:class:`.Dataset` using the pooling method given by ``pooling_name``.

    The pooled dataset is a new one, with data stored in memory on the same device as ``dataset``. For simplicity,
    we iterate through the original dataset and apply pooling on each element.

    :param dataset: The dataset to pool.
    :param pooling_name: The pooling method, either "mean" or "hamming".
    """
    labels, source = dataset.labels, dataset.accessor
    indices = {i: (i, i + 1) for i in range(len(labels))}
    pooling_fn = pooling_function(pooling_name)
    data = torch.stack([pooling_fn(source.batched([i]).data[0]) for i in range(len(source))], dim=0)
    accessor = InMemoryAccessor(indices, data, source.device)
    return PooledDataset(pooling=pooling_name, labels=labels, accessor=accessor)
