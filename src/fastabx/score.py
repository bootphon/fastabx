"""Score the ABX task for each cell and collapse the scores into a final score."""

from collections.abc import Sequence
from pathlib import Path

import polars as pl
import polars.selectors as cs
from tqdm import tqdm

from fastabx.alignment import Alignment, AlignmentName, alignment_function
from fastabx.cell import INDEX_COLUMNS
from fastabx.constraints import Constraints
from fastabx.distance import Distance, DistanceName, distance_function
from fastabx.group import GroupReducer, group_cells, reader
from fastabx.task import Task
from fastabx.utils import display_name, hide_progress, prefetch
from fastabx.verify import CELL_INDEX_COLUMNS, InvalidLevelsError, verify_score_levels

__all__ = ["CollapseError", "EmptyScoreError", "Score"]


def pl_weighted_mean(value_col: str, weight_col: str) -> pl.Expr:
    """Generate a Polars aggregation expression to take a weighted mean.

    https://github.com/pola-rs/polars/issues/7499#issuecomment-2569748864
    """
    values = pl.col(value_col)
    weights = pl.when(values.is_not_null()).then(weight_col)
    return weights.dot(values).truediv(weights.sum()).fill_nan(None)


class CollapseError(Exception):
    """Something wrong happened when collapsing the ``Score``."""

    def __init__(self, *, are_set: bool, conditions: Sequence[str] = ()) -> None:
        if are_set:
            msg = "Cannot set `weighted=True` and `levels` at the same time."
        else:
            msg = (
                f"Either set `levels` or `weighted=True`. Collapsing without `levels` only works when the cells "
                f"have exactly two condition columns left (the ON condition of A and of B), but these have "
                f"{len(conditions)}: {list(conditions)}. Use `levels` to choose in which order to average those "
                f"conditions, or `weighted=True` to average every cell weighted by its size."
            )
        super().__init__(msg)


class EmptyScoreError(Exception):
    """Every cell has a null score, so there is nothing left to average."""

    def __init__(self) -> None:
        super().__init__(
            "Every cell has a null score, so collapsing them would average nothing. This only happens with "
            "`constraints`: not a single cell kept a valid triplet. Loosen the constraints, or check that "
            "they name the labels you meant (with the `_a`, `_b` and `_x` suffixes)."
        )


def format_score_levels(levels: Sequence[tuple[str, ...] | str]) -> list[tuple[str, ...]]:
    """Put all the levels in tuples."""
    formatted: list[tuple[str, ...]] = []
    for level in levels:
        if isinstance(level, str):
            formatted.append((level,))
        elif isinstance(level, tuple) and all(isinstance(x, str) for x in level):
            formatted.append(level)
        else:
            msg = "'levels' should be list[tuple[str, ...] | str]"
            raise InvalidLevelsError(msg)
    return formatted


def score_details(cells: pl.DataFrame, *, levels: Sequence[tuple[str, ...] | str] | None) -> pl.DataFrame:
    """Collapse the scored cells and return the final scores and sizes for each (A, B) pairs."""
    if levels is None:
        conditions = [c for c in cells.columns if c not in {*CELL_INDEX_COLUMNS, "score", "size"}]
        if len(conditions) != 2:
            raise CollapseError(are_set=False, conditions=conditions)
        levels = []
    cells = cells.select(~(INDEX_COLUMNS | cs.ends_with("_x")))
    levels_in_tuples = format_score_levels(levels)
    verify_score_levels(cells.columns, levels_in_tuples)
    for level in levels_in_tuples:
        group_key = cs.exclude("score", "size", *level)
        cells = cells.group_by(group_key, maintain_order=True).agg(pl.col("score").mean(), pl.col("size").sum())
    return cells


def score_task(
    task: Task,
    distance: Distance,
    *,
    alignment: Alignment,
    constraints: Constraints | None = None,
    progress: bool = True,
) -> tuple[list[float | None], list[int | None]]:
    """Score each cell of a :py:class:`.Task` using a given distance and alignment, and return scores and sizes.

    With ``constraints``, the per-triplet mask is carried through the same grouped engine; cells left with no valid
    triplet get a ``None`` score and size.
    """
    accessor, distance = reader(task.dataset.accessor, distance)
    reducer = GroupReducer(len(task), constrained=constraints is not None)
    pbar = tqdm(total=len(task), desc="Scoring each cell", disable=hide_progress(progress=progress))
    for group in prefetch(group_cells(task, accessor, constraints=constraints)):
        reducer.add(group, distance, alignment=alignment, is_symmetric=task.is_symmetric)
        pbar.update(len(group.positions))
    pbar.close()
    return reducer.finalize()


class Score:
    """Compute the score of a :py:class:`.Task` using a given ``distance``.

    All the scores reported by this class are ABX error rates (1 - discriminability).
    Lower is better, and chance level is 0.5.

    Additional :py:class:`.Constraints` can be provided to restrict the possible triplets in each cell.

    The full scoring runs eagerly in ``__init__``: constructing a ``Score`` is the expensive step,
    and ``collapse``/``details`` afterwards are cheap.

    :param task: The :py:class:`.Task` to score.
    :param distance: The distance to use, either the name of a built-in one ("euclidean", "cosine",
        "angular", "kl_symmetric", "identical") or a custom :py:class:`.Distance` callable.
    :param alignment: How to reduce the frame-level cost lattice to one distance per pair of sequences,
        either the name of a built-in alignment ("dtw") or a custom :py:class:`.Alignment`.
        Defaults to "dtw". Bypassed entirely when the dataset is pooled, since there is nothing to align.
    :param constraints: Optional constraints to restrict the possible triplets.
    :param progress: Whether to display a progress bar while scoring the cells.
    """

    def __init__(
        self,
        task: Task,
        distance: DistanceName | Distance,
        *,
        alignment: AlignmentName | Alignment = "dtw",
        constraints: Constraints | None = None,
        progress: bool = True,
    ) -> None:
        self.distance = distance
        self.alignment = alignment
        scores, sizes = score_task(
            task,
            distance_function(distance),
            alignment=alignment_function(alignment),
            constraints=constraints,
            progress=progress,
        )
        self._cells = task.cells.select(cs.exclude("description", "header")).with_columns(
            score=pl.Series(scores, dtype=pl.Float64), size=pl.Series(sizes, dtype=pl.Int64)
        )

    @property
    def cells(self) -> pl.DataFrame:
        """Scored cells.

        The ``score`` column is the ABX error rate of each cell, and ``size`` its number of triplets.
        """
        return self._cells

    def __repr__(self) -> str:
        distance, align = display_name(self.distance), display_name(self.alignment)
        return f"Score({len(self.cells)} cells, {distance} distance, {align} alignment)"

    def write_csv(self, file: str | Path) -> None:
        """Write the results of all the cells to a CSV file.

        Nested list columns (the per-cell ``index_a``/``index_b``/``index_x``) are dropped, since
        CSV cannot represent them. Use ``self.cells`` directly to keep them.

        :param file: Path to the output CSV file.
        """
        self.cells.select(cs.exclude(pl.List)).write_csv(file)

    def details(self, *, levels: Sequence[tuple[str, ...] | str] | None = None) -> pl.DataFrame:
        """Collapse the scored cells and return the final ABX error rates and sizes for each (A, B) pairs.

        :param levels: List of levels to collapse. The order matters a lot.
        """
        return score_details(self.cells, levels=levels)

    def collapse(self, *, levels: Sequence[tuple[str, ...] | str] | None = None, weighted: bool = False) -> float:
        """Collapse the scored cells into the final ABX error rate.

        Use either `levels` or `weighted=True` to collapse the scores.

        :param levels: List of levels to collapse. The order matters a lot.
        :param weighted: Whether to collapse the scores using a mean weighted by the size of the cells.
        :returns: The overall ABX error rate, between 0 and 1.
        """
        if weighted:
            if levels is not None:
                raise CollapseError(are_set=True)
            collapsed = self.cells.select(pl_weighted_mean("score", "size")).item()
        else:
            collapsed = self.details(levels=levels)["score"].mean()
        if collapsed is None:
            raise EmptyScoreError
        return float(collapsed)  # ty: ignore[invalid-argument-type]
