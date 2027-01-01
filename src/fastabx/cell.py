"""Cell module. A ``Cell`` is the unit of work for the ABX :py:class:`.Task` and :py:class:`.Score`."""

from dataclasses import dataclass

import polars as pl
import polars.selectors as cs

from fastabx.accessor import Batch
from fastabx.verify import CELL_INDEX_COLUMNS, MIN_A_LEN, verify_cell

__all__ = ["Cell", "CellIndices"]

GROUP_COLUMNS = ("group_a", "group_b", "group_x")
INDEX_COLUMNS = cs.by_name(*CELL_INDEX_COLUMNS, require_all=False)


@dataclass(frozen=True, eq=False)
class Cell:
    """Individual cell of the ABX task.

    Cells are the unit of work for the ABX :py:class:`.Task` and :py:class:`.Score`.
    They are collections of triplets (A, B, X) that share the same values for the ``on``, ``by`` and ``across``
    conditions.

    :param a: Batch of A samples.
    :param b: Batch of B samples.
    :param x: Batch of X samples.
    :param header: Short string identifying the cell.
    :param description: Long string describing the cell.
    :param is_symmetric: Whether or not the cell is symmetric (i.e., A and X are the same set).
    """

    a: Batch
    b: Batch
    x: Batch
    header: str
    description: str
    is_symmetric: bool

    def __post_init__(self) -> None:
        verify_cell((self.a.data, self.a.sizes), (self.b.data, self.b.sizes), (self.x.data, self.x.sizes))

    @property
    def num_triplets(self) -> int:
        """Number of triplets in the cell."""
        nx = self.a.data.size(0) - 1 if self.is_symmetric else self.x.data.size(0)
        return self.a.data.size(0) * self.b.data.size(0) * nx

    @property
    def needs_alignment(self) -> bool:
        """Whether any sample in this cell spans several frames, and so has to be aligned."""
        return not (1 == self.a.data.size(1) == self.b.data.size(1) == self.x.data.size(1))

    def __len__(self) -> int:
        return self.num_triplets

    def __repr__(self) -> str:
        return "Cell(\n\t" + ")\n\t".join(self.description.split("), ")) + "\n)"


@dataclass(frozen=True, eq=False)
class CellIndices:
    """The cells of a task, before the datapoints of A, B and X are attached to them.

    The same group of datapoints appears in many cells. Until :py:meth:`attach`, cells only refer to it by its number,
    so they are cheap to filter, sort and subsample.

    :param cells: One row per cell, with its conditions and the numbers ``group_a``, ``group_b`` and ``group_x`` of its
        groups of datapoints. A and X are the same group if there are no across conditions.
    :param groups: One row per group, with its number ``group`` and the list ``index`` of its datapoints, which are row
        indices into ``dataset.labels``. The numbers must be unique.
    """

    cells: pl.LazyFrame
    groups: pl.LazyFrame

    def attach(self) -> pl.LazyFrame:
        """Return the cells with their ``index_a``, ``index_b`` and ``index_x`` lists."""
        cells = self.cells
        for number, name in zip(GROUP_COLUMNS, CELL_INDEX_COLUMNS, strict=True):
            lists = self.groups.select(pl.col("group").alias(number), pl.col("index").alias(name))
            cells = cells.join(lists, on=number, how="left", maintain_order="left", validate="m:1")
        return cells.select(cs.exclude(GROUP_COLUMNS))


def number_groups(cells: pl.LazyFrame, lookup: pl.LazyFrame) -> CellIndices:
    """Name the ``__lookup`` numbers used to build the cells, now that they cannot collide with a condition."""
    names = dict(zip(("__lookup", "__lookup_b", "__lookup_x"), GROUP_COLUMNS, strict=True))
    return CellIndices(cells.rename(names), lookup.select(pl.col("__lookup").alias("group"), "index"))


def cell_indices_on_by(df: pl.LazyFrame, on: str, by: list[str]) -> CellIndices:
    """Generate the cells for the ABX task given 'on' and 'by' conditions, without their datapoints."""
    df = (
        df.select([on, *by])
        .with_row_index()
        .group_by([on, *by], maintain_order=True)
        .agg(pl.col("index"))
        .with_columns(len=pl.col("index").list.len())
        .with_row_index(name="__lookup")
    )
    cells = df.select(cs.exclude("index"))
    cells = (
        cells.join(cells, on=by or None, suffix="_b", how="inner" if by else "cross")  # A_by == B_by
        .filter(pl.col(on) != pl.col(f"{on}_b"), pl.col("len") >= MIN_A_LEN)  # A_on != B_on,  A_len >= MIN_A_LEN
        .select(cs.exclude("len", "len_b"))
        .sort("__lookup", "__lookup_b")
        .with_columns(__lookup_x=pl.col("__lookup"))  # X and A are the same set
    )
    return number_groups(cells, df)


def cells_on_by(df: pl.LazyFrame, on: str, by: list[str]) -> pl.LazyFrame:
    """Generate the cells for the ABX task given 'on' and 'by' conditions.

    The 'by' condition is optional, the function still works if 'by' is an empty list.
    """
    return cell_indices_on_by(df, on, by).attach()


class NoAcrossError(ValueError):
    """To raise if you expect 'across' conditions but received none."""

    def __init__(self) -> None:
        super().__init__("across must be non-empty")


def cell_indices_on_by_across(df: pl.LazyFrame, on: str, by: list[str], across: list[str]) -> CellIndices:
    """Generate the cells for the ABX task given 'on', 'by' and 'across' conditions, without their datapoints."""
    if not across:
        raise NoAcrossError
    df = (
        df.select([on, *by, *across])
        .with_row_index()
        .group_by([on, *by, *across], maintain_order=True)
        .agg(pl.col("index"))
        .with_row_index(name="__lookup")
    )
    cells = df.select(cs.exclude("index"))
    cells = (
        cells.join(cells, on=by + across, suffix="_b", how="inner")  # A_{by, across} == B_{by, across}
        .filter(pl.col(on) != pl.col(f"{on}_b"))  # A_on != B_on
        .join(cells, on=[on, *by], suffix="_x", how="inner")  # A_on == X_on (so B_on != X_on), A_by, B_by == X_by
        .filter(*[pl.col(c) != pl.col(f"{c}_x") for c in across])  # A_across, B_across != X_across
        .sort("__lookup", "__lookup_b", "__lookup_x")
    )
    return number_groups(cells, df)


def cells_on_by_across(df: pl.LazyFrame, on: str, by: list[str], across: list[str]) -> pl.LazyFrame:
    """Generate the cells for the ABX task given 'on', 'by' and 'across' conditions."""
    return cell_indices_on_by_across(df, on, by, across).attach()


def cell_description(on: str, by: list[str], across: list[str]) -> pl.Expr:
    """Long description of a cell."""
    cell = f"ON({on}_ax = " + pl.col(on).cast(pl.String) + f", {on}_b = " + pl.col(f"{on}_b").cast(pl.String) + ")"
    if by:
        cell += ", " + pl.concat_str([f"BY({c}_abx = " + pl.col(c).cast(pl.String) + ")" for c in by], separator=", ")
    if across:
        exprs = [
            f"{c}_ab = " + pl.col(c).cast(pl.String) + f", {c}_x = " + pl.col(f"{c}_x").cast(pl.String) for c in across
        ]
        cell += ", " + pl.format("ACROSS({})", pl.concat_str(exprs, separator=", "))
    return cell


def cell_header(on: str, by: list[str], across: list[str]) -> pl.Expr:
    """Header of a cell."""
    return pl.concat_str([on, f"{on}_b"] + by + across + [f"{c}_x" for c in across], separator="-")
