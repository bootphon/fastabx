"""Task module. The Task class builds all the cells for the 'by', 'on' and 'across' conditions."""

from collections.abc import Generator

import polars as pl

from fastabx.cell import Cell, cell_description, cell_header, cell_indices_on_by, cell_indices_on_by_across
from fastabx.dataset import Dataset
from fastabx.subsample import Subsampler, subsample_cell_indices
from fastabx.verify import (
    CELL_INDEX_COLUMNS,
    InputTypeError,
    verify_conditions_exist,
    verify_dataset_labels,
    verify_precomputed_cells,
    verify_task_conditions,
    verify_task_is_not_empty,
)

__all__ = ["Task"]


def task_cells(
    dataset: Dataset,
    on: str,
    by: list[str],
    across: list[str],
    subsampler: Subsampler | None,
) -> pl.DataFrame:
    """Build cells from the dataset and the task conditions."""
    if across:
        indices = cell_indices_on_by_across(dataset.labels.lazy(), on, by, across)
    else:
        indices = cell_indices_on_by(dataset.labels.lazy(), on, by)
    if type(subsampler) is Subsampler:
        max_x_across = subsampler.max_x_across if across else None
        cells = subsample_cell_indices(indices, subsampler.max_size_group, max_x_across, subsampler.seed).attach()
    else:
        cells = indices.attach()
        if subsampler is not None:  # A subclass may override how the complete cells are subsampled.
            cells = subsampler(cells, with_across=bool(across))
    return cells.collect()


class Task:
    """The ABX task class.

    A Task builds all the :py:class:`.Cell` given ``on``, ``by`` and ``across`` conditions.
    It can be subsampled to limit the number of cells.

    To bypass the standard construction with a precomputed cells DataFrame, use
    :py:meth:`Task.from_cells` instead.

    Every condition must be a column of ``dataset.labels``.

    :param dataset: The dataset containing the features and the labels.
    :param on: The ``on`` condition.
    :param by: The list of ``by`` conditions.
    :param across: The list of ``across`` conditions.
    :param subsampler: An optional subsampler to limit the number of cells and their sizes.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        on: str,
        by: list[str] | None = None,
        across: list[str] | None = None,
        subsampler: Subsampler | None = None,
    ) -> None:
        for conditions in (by, across):
            if isinstance(conditions, str):
                raise InputTypeError(list, str)
        by, across = by or [], across or []
        conditions = [on, *by, *across]
        verify_task_conditions(conditions)
        verify_conditions_exist(dataset.labels.columns, conditions)
        verify_dataset_labels(dataset.labels.select(conditions))
        cells = task_cells(dataset, on, by, across, subsampler)
        verify_task_is_not_empty(len(cells), on, by, across)
        self._set_parts(
            dataset,
            cells,
            on=on,
            by=by,
            across=across,
            is_symmetric=not bool(across),
            header=cell_header(on, by, across),
            description=cell_description(on, by, across),
            subsampler_description=subsampler.description(with_across=bool(across)) if subsampler is not None else "",
        )

    def _set_parts(
        self,
        dataset: Dataset,
        cells: pl.DataFrame,
        *,
        on: str,
        by: list[str],
        across: list[str],
        is_symmetric: bool,
        header: pl.Expr,
        description: pl.Expr,
        subsampler_description: str,
    ) -> None:
        self.dataset = dataset
        self.on = on
        self.by = by
        self.across = across
        self.is_symmetric = is_symmetric
        self._header = header
        self._description = description
        self._subsampler_description = subsampler_description
        self._cells = cells

    @classmethod
    def from_cells(cls, dataset: Dataset, cells: pl.DataFrame, *, is_symmetric: bool) -> "Task":
        """Build a Task from a precomputed cells DataFrame.

        Use this when you have hardcoded your own triplets and want to skip the
        standard ``on``/``by``/``across`` construction. The DataFrame must have the columns
        ``index_a``, ``index_b`` and ``index_x``: lists of row indices into ``dataset.labels``.

        It can also have a ``header`` and a ``description``, two strings that are only used to display each
        :py:class:`.Cell`. By default, they are the position of the cell and the sizes of A, B and X.

        :param dataset: The dataset containing the features and the labels.
        :param cells: The precomputed cells DataFrame.
        :param is_symmetric: Whether each cell's A and X share the same rows (no across condition).
        """
        verify_precomputed_cells(cells, num_items=len(dataset.accessor), is_symmetric=is_symmetric)
        task = cls.__new__(cls)
        task._set_parts(  # ruff: ignore[private-member-access]
            dataset,
            cells,
            on="",
            by=[],
            across=[],
            is_symmetric=is_symmetric,
            header=pl.col("header") if "header" in cells.columns else pl.lit(None),
            description=pl.col("description") if "description" in cells.columns else pl.lit(None),
            subsampler_description="",
        )
        return task

    @property
    def cells(self) -> pl.DataFrame:
        """Read-only view of the task's cells."""
        return self._cells

    def __len__(self) -> int:
        return len(self.cells)

    def __getitem__(self, i: int) -> Cell:
        num_cells = len(self)
        index = i + num_cells if i < 0 else i
        if index < 0 or index >= num_cells:
            msg = f"Cell index {i} out of range for a task with {num_cells} cells"
            raise IndexError(msg)
        return next(self._gather(self.cells.slice(index, 1), index))

    def __iter__(self) -> Generator[Cell, None, None]:
        start = 0
        for cells in self.cells.iter_slices():
            yield from self._gather(cells, start)
            start += len(cells)

    def _gather(self, cells: pl.DataFrame, start: int) -> Generator[Cell, None, None]:
        """Gather the datapoints of consecutive cells, the first one being at position ``start`` in the task.

        The headers and descriptions are built here, and not stored with the cells, because there can be millions of
        cells and scoring does not use them.
        """
        rows = cells.select(*CELL_INDEX_COLUMNS, header=self._header, description=self._description).iter_rows()
        for i, (index_a, index_b, index_x, header, description) in enumerate(rows, start):
            a, b, x = (self.dataset.accessor.batched(index) for index in (index_a, index_b, index_x))
            yield Cell(
                a=a,
                b=b,
                x=x,
                header=f"cell-{i}" if header is None else header,
                description=f"{len(index_a)} A, {len(index_b)} B, {len(index_x)} X"
                if description is None
                else description,
                is_symmetric=self.is_symmetric,
            )

    def __repr__(self) -> str:
        return (
            f"Task(\n\tON({self.on})"
            + (f"\n\tBY({', '.join(self.by)})" if self.by else "")
            + (f"\n\tACROSS({', '.join(self.across)})" if self.across else "")
            + (f"\n\t{self._subsampler_description}" if self._subsampler_description else "")
            + "\n)"
        )
