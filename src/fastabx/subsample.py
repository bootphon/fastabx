"""Subsample the cells of a task."""

import abc
from collections.abc import Iterable

import polars as pl
import polars.selectors as cs

from fastabx.cell import CellIndices
from fastabx.verify import verify_subsampler_params

__all__ = ["AcrossGroupSubsampler", "BaseSubsampler", "SizeSubsampler", "Subsampler"]


class BaseSubsampler(abc.ABC):
    """Base class of the subsamplers of a :py:class:`.Task`.

    Implement ``__call__`` to subsample the cells in your own way.
    Subsamplers are chained with ``+``: ``first + second`` applies ``first``, then ``second``.
    """

    @abc.abstractmethod
    def __call__(self, indices: CellIndices) -> CellIndices:
        """Return the cells to keep, and the datapoints to keep in each group."""

    def description(self) -> str:
        """Return a description of the subsampling, displayed with the task."""
        return type(self).__name__

    def __add__(self, other: "BaseSubsampler") -> "BaseSubsampler":
        """Chain two subsamplers."""
        return ConcatSubsampler([self, other])


class ConcatSubsampler(BaseSubsampler):
    """Apply several subsamplers, one after the other."""

    def __init__(self, subsamplers: Iterable[BaseSubsampler]) -> None:
        self.subsamplers = list(subsamplers)

    def __call__(self, indices: CellIndices) -> CellIndices:
        """Apply each subsampler."""
        for subsampler in self.subsamplers:
            indices = subsampler(indices)
        return indices

    def description(self) -> str:
        """Return the descriptions of all the subsamplers."""
        return ", ".join(subsampler.description() for subsampler in self.subsamplers)


class SizeSubsampler(BaseSubsampler):
    """Limit each group of datapoints, and so the A, B and X of each cell, to ``size`` datapoints.

    A group keeps the same datapoints in all the cells where it appears. This is why A and X remain the same set in
    symmetric cells, where scoring relies on it to drop the diagonal. The same permutation is applied to all the groups
    of the same length: the datapoints they retain are correlated rather than drawn independently.

    :param size: Maximum number of instances of A, B, or X in each :py:class:`.Cell`.
    :param seed: The random seed for the subsampling, default is 0.
    """

    def __init__(self, size: int, seed: int = 0) -> None:
        verify_subsampler_params(size, seed=seed)
        self.size = int(size)
        self.seed = int(seed)

    def __call__(self, indices: CellIndices) -> CellIndices:
        """Subsample the groups."""
        shuffled = pl.col("index").explode(empty_as_null=False).shuffle(seed=self.seed).implode().over("group")
        return CellIndices(indices.cells, indices.groups.with_columns(shuffled.list.head(self.size)))

    def description(self) -> str:
        """Return a description of the subsampling."""
        return f"maximal number of A, B, or X in a cell: {self.size}"


class AcrossGroupSubsampler(BaseSubsampler):
    """Limit the number of X considered for given A and B, when using "across" conditions.

    An (A, B) pair has one cell for each observed combination of the "across" values of X: at most ``size`` of them are
    kept. A task without "across" conditions is left unchanged.

    :param size: Maximum number of X considered for given values of A and B.
    :param seed: The random seed for the subsampling, default is 0.
    """

    def __init__(self, size: int, seed: int = 0) -> None:
        verify_subsampler_params(size, seed=seed)
        self.size = int(size)
        self.seed = int(seed)

    def __call__(self, indices: CellIndices) -> CellIndices:
        """Subsample the cells."""
        of_x = cs.ends_with("_x")
        if indices.cells.select(of_x).collect_schema().names() == ["group_x"]:
            return indices
        sampled = pl.struct(of_x).shuffle(self.seed).head(self.size).alias("__group")
        cells = (
            indices.cells.group_by("group_a", "group_b", maintain_order=True)
            .agg((~of_x).first(), sampled)
            .explode("__group", empty_as_null=False)
            .unnest("__group")
        )
        return CellIndices(cells, indices.groups)

    def description(self) -> str:
        """Return a description of the subsampling."""
        return f"maximal number of X for (A, B): {self.size}"


class Subsampler(ConcatSubsampler):
    """Subsample the ABX :py:class:`.Task`.

    Each cell is limited to ``max_size_group`` items for A, B and X independently.
    When using "across" conditions, each group of (A, B) is limited to ``max_x_across`` possible values for X.
    Subsampling for one or more conditions can be disabled by setting the corresponding argument to ``None``.

    .. note::
        The subsampling is reproducible given ``seed``, but it is not an i.i.d. sample. A single fixed seed
        shuffles every cell, and the same permutation is applied to all the groups of the same length. This is
        what keeps A and X in step in symmetric cells (where they are the same set, and where scoring relies on
        it to drop the diagonal), and the flip side is that the items retained in cells of equal size are
        correlated rather than drawn independently.

    :param max_size_group: Maximum number of instances of A, B, or X in each :py:class:`.Cell`.
        Set to 10 in the original ZeroSpeech ABX code. Disabled if set to ``None``.
    :param max_x_across: In the "across" speaker mode, maximum number of X considered for given values of A and B.
        Set to 5 in the original ZeroSpeech ABX code. Disabled if set to ``None``.
    :param seed: The random seed for the subsampling, default is 0.
    """

    def __init__(self, max_size_group: int | None, max_x_across: int | None, seed: int = 0) -> None:
        verify_subsampler_params(seed=seed)  # Even if everything is disabled.
        subsamplers: list[BaseSubsampler] = []
        if max_x_across is not None:
            subsamplers.append(AcrossGroupSubsampler(max_x_across, seed))
        if max_size_group is not None:
            subsamplers.append(SizeSubsampler(max_size_group, seed))
        super().__init__(subsamplers)
