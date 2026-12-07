"""Subsampling of the cells of a :py:class:`.Task`."""

import abc
from collections.abc import Iterable

import polars as pl
import polars.selectors as cs

from fastabx.cell import INDEX_COLUMNS
from fastabx.verify import verify_subsampler_params

__all__ = ["AcrossGroupSubsampler", "ConcatSubsampler", "SizeSubsampler", "Subsampler", "librilight_subsampler"]


def subsample_each_cell(df: pl.LazyFrame, size: int, seed: int) -> pl.LazyFrame:
    """Subsample each cell by taking at most ``size`` instances of A, B, and X independently.

    The shuffle uses a single fixed ``seed`` under ``.over("__group")``. Because ``shuffle(seed)``
    applies the *same* permutation to every equal-length group, this is what keeps A and X in step
    for symmetric cells (where ``index_a == index_x``): both columns are shuffled identically, so
    ``.head(size)`` selects the same subset and the diagonal exclusion in scoring stays valid.

    The flip side is that the choice of which items survive is correlated across cells of the same
    size rather than drawn independently per cell. This is intentional (it preserves the A/X
    invariant and keeps the subsampling reproducible), but it is *not* an i.i.d. sample; do not rely
    on per-cell independence of the retained items.
    """
    return (
        df.with_row_index("__group")
        .with_columns(
            INDEX_COLUMNS.explode(empty_as_null=False).shuffle(seed=seed).implode().over("__group").list.head(size)
        )
        .select(cs.exclude("__group"))
    )


def subsample_across_group(df: pl.LazyFrame, size: int, seed: int) -> pl.LazyFrame:
    """Retain up to ``size`` observed tuples of X conditions for each A/B condition group.

    Cells without an ACROSS condition have no X conditions, and are returned unchanged.
    """
    x_cols = [c for c in df.collect_schema() if c.endswith("_x") and c != "index_x"]
    if not x_cols:
        return df
    group_cols = df.select(~(INDEX_COLUMNS | cs.ends_with("_x"))).collect_schema().names()
    return (
        df.group_by(group_cols, maintain_order=True)
        .agg(pl.struct(x_cols).unique(maintain_order=True).shuffle(seed).head(size).alias("__group"))
        .explode("__group", empty_as_null=False)
        .unnest("__group")
        .join(df, on=[*group_cols, *x_cols], how="left", maintain_order="left")
    )


class Subsampler(abc.ABC):
    """Subsample the ABX :py:class:`.Task`.

    Subsamplers can be chained with ``+``: ``first + second`` applies ``first``, then ``second``.
    See :py:func:`librilight_subsampler` for the subsampling done in Libri-Light and ZeroSpeech 2021.

    .. note::
        The subsampling is reproducible given ``seed``, but it is not an i.i.d. sample. A single fixed seed
        shuffles every cell, and the same permutation is applied to all the groups of the same length. This is
        what keeps A and X in step in symmetric cells (where they are the same set, and where scoring relies on
        it to drop the diagonal), and the flip side is that the items retained in cells of equal size are
        correlated rather than drawn independently.
    """

    _description: str

    def description(self) -> str:
        """Return a description of the subsampling."""
        return self._description

    @abc.abstractmethod
    def __call__(self, cells: pl.LazyFrame) -> pl.LazyFrame:
        """Subsample the cells."""

    def __add__(self, other: "Subsampler") -> "ConcatSubsampler":
        """Chain multiple :py:class:`.Subsampler`."""
        return ConcatSubsampler([self, other])

    def __repr__(self) -> str:
        return f"Subsampler({self.description()})"


class ConcatSubsampler(Subsampler):
    """Concatenation of multiple :py:class:`.Subsampler`. Apply them one after the other."""

    def __init__(self, subsamplers: Iterable[Subsampler]) -> None:
        self._subsamplers = list(subsamplers)
        self._description = ", ".join(subsampler.description() for subsampler in self._subsamplers)

    def __call__(self, cells: pl.LazyFrame) -> pl.LazyFrame:
        """Subsample the cells."""
        for subsampler in self._subsamplers:
            cells = subsampler(cells)
        return cells


class SizeSubsampler(Subsampler):
    """Subsample each cell by taking at most ``size`` instances of A, B, and X independently.

    :param seed: The random seed for the subsampling.
    :param size: Maximum number of instances of A, B, or X in each :py:class:`.Cell`.
        Set to 10 in the original ZeroSpeech ABX code.
    """

    def __init__(self, seed: int, size: int) -> None:
        verify_subsampler_params(size, seed=seed)
        self._seed = seed
        self._size = size
        self._description = f"maximal number of A, B, or X in a cell: {self._size}"

    def __call__(self, cells: pl.LazyFrame) -> pl.LazyFrame:
        """Subsample the cells."""
        return subsample_each_cell(cells, self._size, self._seed)


class AcrossGroupSubsampler(Subsampler):
    """Subsample each group of "across" conditions by taking ``size`` possible values for X in each group.

    Each group of (A, B) is limited to ``size`` distinct observed combinations of the ACROSS values that X can take.
    With several ACROSS columns, complete tuples are sampled. A :py:class:`.Task` without ACROSS conditions is left
    unchanged.

    :param seed: The random seed for the subsampling.
    :param size: Maximum number of X considered for given values of A and B.
        Set to 5 in the original ZeroSpeech ABX code.
    """

    def __init__(self, seed: int, size: int) -> None:
        verify_subsampler_params(size, seed=seed)
        self._seed = seed
        self._size = size
        self._description = f"maximal number of X for (A, B): {self._size}"

    def __call__(self, cells: pl.LazyFrame) -> pl.LazyFrame:
        """Subsample the cells."""
        return subsample_across_group(cells, self._size, self._seed)


def librilight_subsampler(seed: int, max_size_group: int | None, max_x_across: int | None) -> Subsampler | None:
    """Replicate the subsampling of Libri-Light.

    The ACROSS groups are subsampled first, then each cell. Returns ``None`` if both are disabled.

    :param seed: The random seed for the subsampling.
    :param max_size_group: Maximum number of instances of A, B, or X in each :py:class:`.Cell`
        (see :py:class:`.SizeSubsampler`). Set to 10 in the original ZeroSpeech ABX code. Disabled if ``None``.
    :param max_x_across: In the "across" speaker mode, maximum number of X considered for given values of A and B
        (see :py:class:`.AcrossGroupSubsampler`). Set to 5 in the original ZeroSpeech ABX code. Disabled if ``None``.
    """
    verify_subsampler_params(max_size_group, max_x_across, seed=seed)
    subsamplers: list[Subsampler] = []
    if max_x_across is not None:
        subsamplers.append(AcrossGroupSubsampler(seed, max_x_across))
    if max_size_group is not None:
        subsamplers.append(SizeSubsampler(seed, max_size_group))
    match subsamplers:
        case []:
            return None
        case [subsampler]:
            return subsampler
        case _:
            return ConcatSubsampler(subsamplers)
