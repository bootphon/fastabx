"""How the features are read to be compared: as they are, or normalized for the angular distance."""

from dataclasses import dataclass
from typing import Self

import numpy as np
import torch
from torch import Tensor

from fastabx.accessor import Accessor, ArrayLike, Batch
from fastabx.distance import Distance, angular_distance, frame_norms, unit_angular_distance, unit_frames
from fastabx.engine.plan import length_blocks
from fastabx.limits import Strategy

__all__ = []


@dataclass(frozen=True, slots=True)
class UnitFrames:
    """Read the features of an accessor with their frames normalized, once per read. The accessor is left unchanged."""

    accessor: Accessor

    @property
    def device(self) -> torch.device:
        """Device of the features."""
        return self.accessor.device

    def __len__(self) -> int:
        return len(self.accessor)

    def lengths(self, indices: ArrayLike) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
        """Return the number of frames of each datapoint."""
        return self.accessor.lengths(indices)

    def batched(self, indices: ArrayLike) -> Batch:
        """Gather the given datapoints, and normalize their frames."""
        batch = self.accessor.batched(indices)
        return Batch(unit_frames(batch.data), batch.sizes)


def reader(accessor: Accessor, distance: Distance) -> tuple[Accessor, Distance]:
    """Return how to read features to compare many sequences to many others, and the distance between what is read.

    Frames are then normalized once per read, and not once per comparison.
    """
    if distance is angular_distance:
        return UnitFrames(accessor), unit_angular_distance
    return accessor, distance


@dataclass(frozen=True, slots=True)
class InverseNorms:
    """The inverse of the norm of each frame of some datapoints, computed once for all the pairs they belong to.

    Lists of pairs read the same frames many times. Normalizing them each time would take longer than
    comparing them.

    :param values: The inverse norms, one datapoint after the other: 0 for a null frame, and in a last additional value
        for the padding.
    :param starts: Where each datapoint starts in ``values``, by datapoint index.
    :param lengths: The number of frames of each datapoint, by datapoint index.
    :param has_null: Whether there are null frames.
    """

    values: Tensor
    starts: Tensor
    lengths: Tensor
    has_null: bool

    @classmethod
    def read(cls, accessor: Accessor, items: np.ndarray) -> Self | None:
        """Read the given datapoints once. Return ``None`` if they must be normalized before they are compared.

        :param accessor: The dataset's :py:class:`.Accessor`.
        :param items: The datapoint indices, without duplicates.
        """
        lengths = accessor.lengths(items)
        order = lengths.argsort(kind="stable")
        items, lengths = items[order], lengths[order]
        values, has_null = [], False
        for start, stop in length_blocks(lengths, Strategy.length_ratios[0]):
            batch = accessor.batched(items[start:stop])
            found = frame_norms(batch.data)
            if found is None:
                return None
            norms, null = found
            in_item = torch.arange(norms.size(1), device=norms.device) < batch.sizes.unsqueeze(1)
            inverse = norms.reciprocal_()
            if null is not None:
                inverse.masked_fill_(null, 0)
                has_null = has_null or bool((null & in_item).any())
            values.append(inverse[in_item])
        by_item = np.zeros((2, int(items.max()) + 1), dtype=np.int64)
        by_item[:, items] = lengths.cumsum() - lengths, lengths
        starts, all_lengths = torch.from_numpy(by_item).to(accessor.device)
        return cls(torch.cat([*values, values[0].new_zeros(1)]), starts, all_lengths, has_null)

    def padded(self, items: Tensor, length: int) -> Tensor:
        """Return the ``(len(items), length)`` inverse norms of some datapoints, padded with 0."""
        frames = torch.arange(length, device=items.device)
        padding = frames >= self.lengths[items].unsqueeze(1)
        return self.values[(self.starts[items].unsqueeze(1) + frames).masked_fill_(padding, -1)]
