"""Score the ABX task for each cell, on resamples of the datapoints too, and collapse the scores into a final score."""

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import polars as pl
import polars.selectors as cs
import torch
from numpy.typing import NDArray
from tqdm import tqdm

from fastabx.alignment import Alignment, AlignmentName, alignment_function
from fastabx.cell import INDEX_COLUMNS
from fastabx.constraints import Constraints
from fastabx.distance import Distance, DistanceName, distance_function
from fastabx.engine import BootstrapReducer, GroupDistances, GroupReducer, PairDistances, score_groups
from fastabx.task import Task
from fastabx.utils import display_name, hide_progress
from fastabx.verify import CELL_INDEX_COLUMNS, InvalidLevelsError, verify_bootstrap_params, verify_score_levels

__all__ = [
    "BootstrapGroupsError",
    "BootstrapScore",
    "CollapseError",
    "EmptyScoreError",
    "Score",
    "SymmetricCollapseError",
]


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


class SymmetricCollapseError(ValueError):
    """``symmetric=True`` needs the ON condition of the task."""

    def __init__(self) -> None:
        super().__init__(
            "`symmetric=True` merges the (a, b) and (b, a) contrasts of the ON condition, but this Score comes from "
            "a Task built with `Task.from_cells`, which has no ON condition."
        )


def pair_directions(labels: pl.DataFrame, on: str) -> tuple[pl.DataFrame, pl.Series, pl.Series]:
    """Find the ``(a, b)`` and ``(b, a)`` cells that share every other condition.

    :param labels: The conditions of the cells.
    :param on: The ON condition of the task.
    :returns: The conditions of each pair, labelled ``(min(a, b), max(a, b))``, and the rows of its two cells. A cell
        whose other direction does not exist is in no pair.
    """
    if not on:
        raise SymmetricCollapseError
    contrast = (on, f"{on}_b")
    pairs = (
        labels.with_columns(pl.min_horizontal(contrast).alias(on), pl.max_horizontal(contrast).alias(f"{on}_b"))
        .with_row_index("__row")
        .group_by(labels.columns, maintain_order=True)
        .agg("__row")
        .filter(pl.col("__row").list.len() == 2)
    )
    return pairs.drop("__row"), pairs["__row"].list.first(), pairs["__row"].list.last()


def symmetrize_cells(cells: pl.DataFrame, on: str) -> pl.DataFrame:
    """Merge the two directions of each contrast: the score is their mean, and the size their sum.

    Both are null when one of the directions is null (no valid triplet under constraints).
    """
    labels, *rows = pair_directions(cells.select(cs.exclude("score", "size") - INDEX_COLUMNS), on)
    first, second = (cells[row] for row in rows)
    return labels.with_columns(score=(first["score"] + second["score"]) / 2, size=first["size"] + second["size"])


def collapse_levels(
    cells: pl.DataFrame, levels: Sequence[tuple[str, ...] | str] | None
) -> tuple[pl.DataFrame, list[tuple[str, ...]]]:
    """Validate the ``levels`` of a collapse and drop the columns it never groups by (indices and ``_x`` labels)."""
    if levels is None:
        conditions = [c for c in cells.columns if c not in {*CELL_INDEX_COLUMNS, "score", "size"}]
        if len(conditions) != 2:
            raise CollapseError(are_set=False, conditions=conditions)
        levels = []
    cells = cells.select(~(INDEX_COLUMNS | cs.ends_with("_x")))
    levels_in_tuples = format_score_levels(levels)
    verify_score_levels(cells.columns, levels_in_tuples)
    return cells, levels_in_tuples


def score_details(cells: pl.DataFrame, *, levels: Sequence[tuple[str, ...] | str] | None) -> pl.DataFrame:
    """Collapse the scored cells and return the final scores and sizes for each (A, B) pairs."""
    cells, levels_in_tuples = collapse_levels(cells, levels)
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
    observe: Callable[[GroupDistances | PairDistances], None] | None = None,
) -> tuple[list[float | None], list[int | None]]:
    """Score each cell of a :py:class:`.Task` using a given distance and alignment, and return scores and sizes.

    With ``constraints``, the per-triplet mask is carried through the same grouped engine; cells left with no valid
    triplet get a ``None`` score and size.

    ``observe`` is called on each part of the distances, once it is counted, to compute something else from them.
    """
    reducer = GroupReducer(len(task), is_symmetric=task.is_symmetric, constrained=constraints is not None)
    parts = score_groups(task, distance, alignment=alignment, constraints=constraints)
    with tqdm(total=len(task), desc="Scoring each cell", disable=hide_progress(progress=progress)) as pbar:
        for part in parts:
            reducer.add(part)
            if observe is not None:
                observe(part)
            pbar.update(len(part.positions))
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
        self.on, self.by, self.across = task.on, list(task.by), list(task.across)
        scores, sizes = score_task(
            task,
            distance_function(distance),
            alignment=alignment_function(alignment),
            constraints=constraints,
            progress=progress,
            observe=self._observe,
        )
        self._cells = task.cells.select(cs.exclude("description", "header")).with_columns(
            score=pl.Series(scores, dtype=pl.Float64), size=pl.Series(sizes, dtype=pl.Int64)
        )

    def _observe(self, part: GroupDistances | PairDistances) -> None:
        """Receive each part of the distances once it is counted. Only useful to subclasses."""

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

    def details(
        self, *, levels: Sequence[tuple[str, ...] | str] | None = None, symmetric: bool = False
    ) -> pl.DataFrame:
        """Collapse the scored cells and return the final ABX error rates and sizes for each (A, B) pairs.

        With ``symmetric=True``, the ``(a, b)`` and ``(b, a)`` cells sharing every other condition are first merged
        into one row labelled ``(min(a, b), max(a, b))``, whose score is the mean of the two directions. A pair is
        dropped when one of its directions does not exist (for instance when ``a`` has a single item there, so it
        cannot be both A and X). The levels are then collapsed as usual.

        :param levels: List of levels to collapse. The order matters a lot.
        :param symmetric: Whether to merge the two directions of each contrast before collapsing.
        """
        cells = symmetrize_cells(self.cells, self.on) if symmetric else self.cells
        return score_details(cells, levels=levels)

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


class BootstrapGroupsError(ValueError):
    """The groups of datapoints of the task cannot be resampled: they are incomplete, or they overlap."""


def draw_group(group: Sequence[int], *, n_replicates: int, seed: int) -> NDArray[np.int64]:
    """Draw how many times each datapoint of a group is in every replicate.

    The generator is seeded by a hash of the group, that is stable across runs unlike :py:func:`hash`.

    :param group: The datapoint indices of the group.
    :returns: A ``(n_replicates, len(group))`` array, where each row is a multinomial draw of ``len(group)`` items.
    """
    n = len(group)
    key = hashlib.blake2b(np.asarray(group, dtype=np.int64).tobytes(), digest_size=16).digest()
    rng = np.random.default_rng([seed, int.from_bytes(key[:8], "little")])
    return rng.multinomial(n, np.full(n, 1 / n), size=n_replicates)


def find_datapoint_groups(task: Task) -> pl.Series:
    """List the distinct groups of datapoints of a task, and check that each of them can be resampled on its own."""
    names = [name for name in CELL_INDEX_COLUMNS if not (task.is_symmetric and name == "index_x")]
    lists = [task.cells.select(index=pl.col(name)).unique() for name in names]
    groups = pl.concat(lists, how="vertical_relaxed").select(pl.col("index").list.sort()).unique(maintain_order=True)
    if task.on:  # Otherwise, the cells are precomputed: the labels do not tell what a complete group is.
        sizes = task.dataset.labels.select(pl.len().over([task.on, *task.by, *task.across])).to_series()
        complete = sizes.gather(groups["index"].list.first())
        if num_incomplete := (groups["index"].list.len() != complete).sum():
            msg = (
                f"`BootstrapScore` needs complete groups of datapoints, but {num_incomplete} groups of this Task only "
                f"hold a subsample of theirs: resampling them would measure the variability of that subsample, not of "
                f"the data. Do not limit the size of the groups (`max_size_group=None` in `Subsampler`). Subsampling "
                f"the cells, with `max_x_across` or `AcrossGroupSubsampler`, is supported."
            )
            raise BootstrapGroupsError(msg)
    members = groups["index"].explode(empty_as_null=False)
    if num_overlapping := len(members) - members.n_unique():
        msg = (
            f"`BootstrapScore` draws each group of datapoints with replacement, so the groups must not overlap. "
            f"In this Task, {num_overlapping} datapoints belong to several `index_a`, `index_b` or `index_x` "
            f"lists, or are repeated in one of them."
        )
        raise BootstrapGroupsError(msg)
    return groups["index"]


def draw_weights(task: Task, *, n_replicates: int, seed: int) -> NDArray[np.int16]:
    """Draw how many times each datapoint of the dataset is in every replicate.

    A resample is expressed as these integer weights over the datapoints, that are never duplicated:

    - all the replicates are counted from the distances of the point estimate, so nothing is ever compared again;
    - excluding the ``x is a`` comparisons is automatic. If a datapoint drawn twice were duplicated, the null distances
      between its copies would always be counted as correct, and the score would be biased;
    - a replicate only reweights the triplets of the point estimate, so the constraints apply as they are.

    There is a single weight per datapoint and replicate, whatever the cells where the datapoint appears: each
    replicate is one resample of the dataset, on which every cell is scored. An independent draw per cell would
    understate the correlation between the cells that share datapoints.

    :returns: A ``(n_replicates, len(dataset.labels))`` array, with zeros for the datapoints that are in no cell.
    """
    out = np.zeros((n_replicates, len(task.dataset.labels)), dtype=np.int16)
    for group in find_datapoint_groups(task).to_list():
        out[:, group] = draw_group(group, n_replicates=n_replicates, seed=seed)
    return out


class BootstrapScore(Score):
    """A :py:class:`.Score` whose cells are also scored on ``n_replicates`` resamples of the datapoints.

    The point estimate is the same as with :py:class:`.Score`, and the replicates are counted from the same distances.
    Each replicate redraws every group of datapoints with replacement, keeping its size. A group is
    made of the datapoints that share the same ``on``, ``by`` and ``across`` labels. This resamples tokens only:
    the speakers, contexts and phones are held fixed. Collapse the replicates, and optionally resample
    categories too, with :py:func:`.bootstrap`.

    The draw of a group only depends on ``seed``, ``n_replicates`` and the datapoints of the group, so two
    ``BootstrapScore`` built with the same parameters resample their common groups identically. That is what you want
    for a paired comparison of two models or two distances: the difference of their bootstrap distributions is then
    computed on matching resamples.

    .. note::
        Cells with very few items produce degenerate replicates: a cell with two A draws the same item
        twice half the time, leaving no valid ``x != a`` pair. Those replicates score ``nan`` and are skipped
        by the collapse, so tasks made of tiny cells (typically the "across" condition) need more replicates
        for a given precision.

    Memory: the draws take ``2 * n_replicates * len(dataset.labels)`` bytes on the device of the dataset while scoring,
    and the scores and sizes of the replicates take ``16 * n_replicates * num_cells`` bytes on CPU.

    :param task: The :py:class:`.Task` to score. Its groups of datapoints must be complete: see
        :py:class:`.BootstrapGroupsError`.
    :param distance: The distance to use, as in :py:class:`.Score`.
    :param n_replicates: Number of bootstrap replicates to draw.
    :param seed: The random seed of the draws, default is 0.
    :param alignment: The alignment to use, as in :py:class:`.Score`.
    :param constraints: Optional constraints to restrict the possible triplets, in every replicate.
    :param progress: Whether to display a progress bar while scoring the cells.
    """

    def __init__(
        self,
        task: Task,
        distance: DistanceName | Distance,
        *,
        n_replicates: int,
        seed: int = 0,
        alignment: AlignmentName | Alignment = "dtw",
        constraints: Constraints | None = None,
        progress: bool = True,
    ) -> None:
        verify_bootstrap_params(n_replicates, seed=seed)
        self.n_replicates = n_replicates
        self.seed = seed
        weights = torch.from_numpy(draw_weights(task, n_replicates=n_replicates, seed=seed))
        weights = weights.to(task.dataset.accessor.device)
        self._reducer = BootstrapReducer(len(task), weights, is_symmetric=task.is_symmetric)
        super().__init__(task, distance, alignment=alignment, constraints=constraints, progress=progress)
        self._replicates = self._reducer.scores, self._reducer.sizes
        del self._reducer  # Its weights are on the device, and no longer needed.

    def _observe(self, part: GroupDistances | PairDistances) -> None:
        """Count the replicates from the distances of the point estimate."""
        self._reducer.add(part)

    @property
    def replicates(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Scores and sizes of every cell in each replicate, as two ``(num_cells, n_replicates)`` arrays.

        Rows follow the order of ``cells``. Degenerate replicates (no valid ``x != a`` pair left after
        resampling) are ``nan`` in both arrays. Use :py:func:`.bootstrap` to collapse them.
        """
        return self._replicates

    def __repr__(self) -> str:
        return f"Bootstrap{super().__repr__()[:-1]}, {self.n_replicates} bootstrap replicates)"
