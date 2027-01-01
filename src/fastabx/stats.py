"""Statistics on scored ABX tasks: closed-form variances of crossed designs, and bootstrap distributions.

**Closed form.** :py:func:`crossed_mean` gives the mean of a fully crossed design (e.g. speakers x models) and the
unbiased estimator of its variance, the one of a generalized U-statistic. :py:func:`estimate_mean` applies it to
Scores: to the error rate of a group of models, or to the difference of two groups, as in Schatz et al. (PNAS,
Supplementary Materials and Methods 4). Tests, p-values and corrections for multiple comparisons are left to SciPy or
statsmodels.

**Bootstrap.** Two kinds of resampling are supported, and can be combined:

- **tokens**: the items inside each cell, drawn when scoring with :py:class:`.BootstrapScore`. They
  need the distances, so they are computed alongside the point estimate (see ``fastabx.score``).
- **categories**: the values of a condition (speakers, contexts, phones...). Resampling a category never requires
  rescoring: a category drawn ``k`` times counts ``k`` times when the cells are averaged, and a category that was
  not drawn drops out. This is done entirely here, at collapse time.

Resampling categories is defined as duplicating them: a speaker drawn twice behaves as two distinct speakers with
identical cells. A cell involving two values of the same condition (the ``phone``/``phone_b`` contrast, or the
``speaker``/``speaker_x`` pair of an across task) therefore weighs ``w(a) * w(b)``, and no cell ever pairs a value
with one of its own copies.
"""

import functools
import hashlib
import itertools
import math
import operator
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
import polars.selectors as cs
import torch
from numpy.typing import NDArray
from torch import Tensor

from fastabx.cell import INDEX_COLUMNS
from fastabx.limits import Limits
from fastabx.score import BootstrapScore, CollapseError, Score, collapse_levels, pair_directions, symmetrize_cells
from fastabx.verify import verify_bootstrap_params

__all__ = [
    "InvalidDesignError",
    "InvalidResampleError",
    "InvalidUnitError",
    "MismatchedScoresError",
    "NestedBootstrapWarning",
    "bootstrap",
    "crossed_mean",
    "estimate_mean",
]

CONDITION_SUFFIXES = ("", "_b", "_x")


class InvalidResampleError(ValueError):
    """The requested bootstrap cannot be built from this ``Score``."""


class InvalidDesignError(ValueError):
    """The table given to :py:func:`.crossed_mean` is not a fully crossed design."""


class InvalidUnitError(ValueError):
    """The unit of :py:func:`.estimate_mean` must be a BY condition of every ``Score``, left after ``levels``."""


class MismatchedScoresError(ValueError):
    """The Scores given to :py:func:`.estimate_mean` cannot be averaged or compared with each other."""


class NestedBootstrapWarning(UserWarning):
    """Tokens and categories are both resampled, which counts the token variability twice."""


def factor_weights(values: pl.Series, name: str, *, n_replicates: int, seed: int) -> NDArray[np.int64]:
    """Draw the ``(n_replicates, len(values))`` multiplicities of each value of a resampled condition.

    Each row is a with-replacement resample of the values, of the same size. The draw only depends on ``seed`` and
    the condition ``name``, so the same values are drawn for every ``Score`` sharing that condition: comparing two
    models replicate by replicate is a paired comparison.
    """
    key = hashlib.blake2b(name.encode(), digest_size=8).digest()
    rng = np.random.default_rng([seed, int.from_bytes(key, "little")])
    n = len(values)
    return rng.multinomial(n, np.full(n, 1 / n), size=n_replicates)


@dataclass(frozen=True)
class Factor:
    """A resampled condition: its sorted values, and how many times each is drawn, as ``(replicates, values)``."""

    values: pl.Series
    weights: NDArray[np.int64]


def resolve_factors(
    labels: pl.DataFrame, resample: Sequence[str], *, n_replicates: int, seed: int
) -> dict[str, Factor]:
    """Draw every resampled condition, and give its draw to each of its columns (``c``, ``c_b``, ``c_x``)."""
    factors = {}
    for name in dict.fromkeys(resample):
        columns = [name + suffix for suffix in CONDITION_SUFFIXES if name + suffix in labels.columns]
        if not columns:
            msg = f"Cannot resample {name!r}: it is not a condition of the scored task."
            raise InvalidResampleError(msg)
        values = pl.concat([labels[c].rename(name) for c in columns]).unique().sort()
        weights = factor_weights(values, name, n_replicates=n_replicates, seed=seed)
        factors |= dict.fromkeys(columns, Factor(values, weights))
    return factors


@dataclass(frozen=True)
class Step:
    """One level of the collapse: the rows of each group are averaged into one.

    :param group: The group of each row.
    :param n_groups: The number of groups.
    :param draws: For each resampled column that is averaged over, the ``(replicates, values)`` draws of its values,
        and the position of the value of each row. A row counts as many times as the product of these draws.
    """

    group: Tensor
    n_groups: int
    draws: list[tuple[NDArray[np.int64], NDArray[np.integer]]]

    def average(self, scores: Tensor, weights: Tensor, replicates: slice) -> Tensor:
        """Weighted mean of the ``(rows, replicates)`` scores of each group, without the ``nan``."""
        weights = math.prod((torch.from_numpy(draws[replicates].T[rows]) for draws, rows in self.draws), start=weights)
        weights = torch.where(scores.isnan(), 0, weights)
        empty = scores.new_zeros(self.n_groups, scores.size(1))
        total = empty.index_add(0, self.group, weights * scores.nan_to_num())
        return total / empty.index_add(0, self.group, weights)  # 0 / 0 is nan: no valid row was drawn.


def plan_collapse(
    labels: pl.DataFrame, levels: Sequence[tuple[str, ...]], factors: dict[str, Factor]
) -> tuple[list[Step], pl.DataFrame]:
    """Find the groups of each level, that are the same in all the replicates, and the labels of the last ones."""
    steps, labels = [], labels.with_columns(__all=pl.lit(0))  # A column that is always left to group by.
    for level in levels:
        keys = [c for c in labels.columns if c not in level]
        groups = labels.select(keys).unique(maintain_order=True)
        numbered = groups.with_row_index("__group")
        group = labels.join(numbered, on=keys, how="left", nulls_equal=True, maintain_order="left")["__group"]
        draws = [
            (factors[c].weights, factors[c].values.search_sorted(labels[c]).to_numpy()) for c in level if c in factors
        ]
        steps.append(Step(torch.tensor(group.to_numpy(), dtype=torch.int64), len(groups), draws))
        labels = groups
    return steps, labels


def average_replicates(steps: list[Step], scores: Tensor, sizes: Tensor | None) -> NDArray[np.float64]:
    """Average the ``(cells, replicates)`` scores over each level in turn, in every replicate.

    :param sizes: The sizes of the cells, like the scores, if the first level must weigh the cells by their size.
    :returns: The ``(groups, replicates)`` scores of the groups that are left.
    """
    width = max(1, Limits.bootstrap_chunk_elems // max(1, len(scores)))
    parts = []
    for start in range(0, scores.size(1), width):
        replicates = slice(start, start + width)
        part = scores[:, replicates]
        weights = torch.ones_like(part) if sizes is None else sizes[:, replicates]
        for step in steps:
            part = step.average(part, weights, replicates)
            weights = torch.ones_like(part)
        parts.append(part)
    return torch.cat(parts, 1).numpy()


def find_replicates(
    score: Score, *, resample: Sequence[str], n_replicates: int | None, seed: int
) -> tuple[Tensor, Tensor]:
    """Return the ``(cells, replicates)`` scores and sizes: the token replicates, or the point estimate repeated."""
    if isinstance(score, BootstrapScore):
        if n_replicates is not None:
            msg = (
                f"`n_replicates` is set by the {score.n_replicates} token replicates of this BootstrapScore. Omit it, "
                f"or resample categories on a plain Score."
            )
            raise InvalidResampleError(msg)
        if resample:
            warnings.warn(
                "Resampling both tokens and categories counts the token variability twice: it is already part of "
                "the spread between categories. Resample the highest random level only (e.g. speakers), unless "
                "this is what you want.",
                NestedBootstrapWarning,
                stacklevel=3,
            )
        scores, sizes = score.replicates
        return torch.from_numpy(scores), torch.from_numpy(sizes)
    if not resample:
        msg = (
            "There is nothing to resample. Either score the task with `BootstrapScore` to resample the tokens, or "
            "choose which categories to resample with the `resample` argument."
        )
        raise InvalidResampleError(msg)
    if n_replicates is None:
        msg = "`n_replicates` is required when resampling categories without token replicates."
        raise InvalidResampleError(msg)
    verify_bootstrap_params(n_replicates, seed=seed)
    point = score.cells.select(pl.col("score", "size").cast(pl.Float64).fill_null(float("nan")))
    scores, sizes = (torch.tensor(column.to_numpy())[:, None].expand(-1, n_replicates) for column in point)
    return scores, sizes


def resolve_levels(labels: pl.DataFrame, levels: Sequence[tuple[str, ...] | str] | None) -> list[tuple[str, ...]]:
    """Validate the levels, and average over the ``_x`` labels in the first one, as :py:meth:`.Score.details`."""
    kept, in_tuples = collapse_levels(labels, levels)
    of_x = tuple(c for c in labels.columns if c not in kept.columns)
    return [in_tuples[0] + of_x, *in_tuples[1:]] if in_tuples else []


def bootstrap(
    score: Score,
    *,
    levels: Sequence[tuple[str, ...] | str] | None = None,
    weighted: bool = False,
    symmetric: bool = False,
    resample: Sequence[str] = (),
    n_replicates: int | None = None,
    seed: int = 0,
) -> pl.DataFrame:
    """Bootstrap distribution of an ABX score, resampling tokens, categories, or both.

    Every replicate is averaged over ``levels`` with the same logic as :py:meth:`.Score.details`, and the conditions
    that are not in ``levels`` are left in the output. Average over all of them, the contrast included, to get a
    single score per replicate: for a task with ``on="phone"`` and ``by=["speaker"]``,
    ``levels=["speaker", ("phone", "phone_b")]`` gives the distribution of ``score.collapse(levels=["speaker"])``.

    - **tokens** are the items inside each cell. Their replicates come from :py:class:`.BootstrapScore`,
      and are used whenever ``score`` is one. They measure how the score would move with other recordings of
      the *same* speakers, contexts and phones.
    - **categories** are the values of the conditions listed in ``resample`` (e.g. ``["speaker"]``), drawn with
      replacement. They measure how the score would move with *other* speakers. They need no rescoring: use a
      plain :py:class:`.Score` to resample categories only. They must be averaged over in ``levels``: a condition
      left in the output would lose how many times each of its values is drawn.

    Resampling both counts the token variability twice, since it is already part of the spread between categories,
    and emits a :py:class:`NestedBootstrapWarning`. Resampling two crossed conditions (e.g. speakers and contexts)
    overestimates the variance as well.

    :param score: The scored task.
    :param levels: List of levels to collapse, as in :py:meth:`.Score.details`.
    :param weighted: Whether to average over all the cells at once, weighted by their size, as in
        :py:meth:`.Score.collapse`. This leaves a single score per replicate, and cannot be used with ``levels``.
    :param symmetric: Whether to merge the two directions of each contrast first, as in :py:meth:`.Score.details`.
        In a replicate, a pair is ``null`` when one of its directions is.
    :param resample: Conditions whose values are resampled. The ``_b`` and ``_x`` columns of a condition share its
        draw.
    :param n_replicates: Number of replicates when only categories are resampled. With token replicates, it is
        their number and must be omitted.
    :param seed: Seed of the category draws. The token draws are seeded by the :py:class:`.BootstrapScore`.
    :returns: A long DataFrame with the conditions that are left, a ``replicate`` column and a ``score`` column,
        ``null`` when no valid cell is left in that replicate.
    """
    if weighted and levels is not None:
        raise CollapseError(are_set=True)
    scores, sizes = find_replicates(score, resample=resample, n_replicates=n_replicates, seed=seed)
    labels = score.cells.select(cs.exclude("score", "size") - INDEX_COLUMNS)
    factors = resolve_factors(labels, resample, n_replicates=scores.size(1), seed=seed)
    if symmetric:
        labels, *rows = pair_directions(labels, score.on)
        first, second = (torch.tensor(row.to_numpy(), dtype=torch.int64) for row in rows)
        scores, sizes = (scores[first] + scores[second]) / 2, sizes[first] + sizes[second]
    averaged = [tuple(labels.columns)] if weighted else resolve_levels(labels, levels)
    if left := [c for c in factors if c not in itertools.chain.from_iterable(averaged)]:
        msg = f"The resampled columns {left} are left in the output: average over them in `levels`."
        raise InvalidResampleError(msg)
    steps, groups = plan_collapse(labels, averaged, factors)
    averages = average_replicates(steps, scores, sizes if weighted else None)
    n_groups, n_replicates = averages.shape
    return (
        groups[np.repeat(np.arange(n_groups), n_replicates)]
        .with_columns(replicate=np.tile(np.arange(n_replicates), n_groups))
        .with_columns(score=pl.Series(averages.ravel(), nan_to_null=True))
        .select(~(cs.ends_with("_x") | cs.by_name("__all")))
    )


def verify_design(df: pl.DataFrame, *, factors: list[str], value: str, by: list[str]) -> None:
    """Check that the factors, value and groups are distinct columns of ``df``."""
    if not factors:
        msg = "`factors` is empty: give at least one factor, e.g. `factors=['speaker']`."
        raise InvalidDesignError(msg)
    names = [*factors, *by, value]
    if len(set(names)) != len(names):
        msg = f"`factors` ({factors}), `by` ({by}) and `value` ({value!r}) must be distinct columns."
        raise InvalidDesignError(msg)
    if taken := {"estimate", "variance", *(f"n_{f}" for f in factors)}.intersection(by):
        msg = f"The columns {sorted(taken)} of `by` have the name of a result: rename them."
        raise InvalidDesignError(msg)
    if missing := [c for c in names if c not in df.columns]:
        msg = f"No column named {missing} in the table. Its columns are: {df.columns}."
        raise InvalidDesignError(msg)
    values = df[value]
    if values.null_count() or (values.dtype.is_float() and values.is_nan().any()):
        msg = f"The column {value!r} has missing values: drop them, or the cells they belong to, first."
        raise InvalidDesignError(msg)


def verify_crossed(groups: pl.DataFrame, *, factors: list[str], by: list[str]) -> None:
    """Check that every group holds exactly one value per combination of the factors."""
    counts = [pl.col(f"n_{f}") for f in factors]
    full = functools.reduce(operator.mul, counts)
    incomplete = groups.filter((pl.col("__rows") != pl.col("__combinations")) | (pl.col("__rows") != full))
    if not incomplete.is_empty():
        first = incomplete.select(*by, pl.col("__rows").alias("rows"), *counts).row(0, named=True)
        msg = (
            f"{len(incomplete)} group(s) are not fully crossed: each must hold exactly one value for every "
            f"combination of {factors}. First one: {first}."
        )
        raise InvalidDesignError(msg)


def crossed_mean(
    df: pl.DataFrame, *, factors: Sequence[str], value: str = "score", by: Sequence[str] = ()
) -> pl.DataFrame:
    """Mean of a fully crossed design, and the variance of this mean, for every group of ``by``.

    In each group, ``df`` must hold exactly one ``value`` for every combination of the ``factors`` (e.g. every
    speaker x model), and the levels of every factor are treated as independent samples of a population (speakers,
    model seeds...). The variance is that of the estimated mean, not of the values: its square root is the standard
    error. The mean is a generalized U-statistic, and its variance is estimated without bias by ``mean^2 - Q``, ``Q``
    being the average product of two values that differ on every factor.

    A factor with a single level in a group (e.g. one model) is treated as fixed: the variance is then conditional
    on that level. The variance is ``null`` when every factor has a single level. Being unbiased, it can be slightly
    negative when the true variance is close to 0.

    With a single factor, the variance is the usual ``var(ddof=1) / n``.

    The independence of the levels cannot be checked from the table. To average or compare Scores, use
    :py:func:`estimate_mean`, which checks what it can.

    :param df: The table, in long format.
    :param factors: Columns of the random factors, crossed with each other.
    :param value: Column of the values to average.
    :param by: Columns defining independent groups, each with its own mean and variance.
    :returns: One row per group: the ``by`` columns, ``estimate`` (the mean), ``variance`` (of the estimate), and
        ``n_<factor>``, the number of levels of each factor.
    """
    factors, by = list(factors), list(by)
    verify_design(df, factors=factors, value=value, by=by)
    key = [*by, "__group"]  # A group is always needed, even without `by`.
    rows = df.select(*by, *factors, __value=pl.col(value).cast(pl.Float64), __group=pl.lit(0)).with_columns(
        pl.col(f).n_unique().over(key).alias(f"n_{f}") for f in factors
    )
    # The estimator is invariant to a shift of the values: once centered, mean^2 is 0 and nothing cancels out.
    rows = rows.with_columns(__centered=pl.col("__value") - pl.col("__value").mean().over(key))
    # For each row, sum the values of the rows that differ from it on every factor, one factor after the other.
    rows = rows.with_columns(__others="__centered")
    for f in factors:
        same_on_the_rest = [*key, *(g for g in factors if g != f)]
        others = pl.col("__others").sum().over(same_on_the_rest) - pl.col("__others")
        is_fixed = pl.col(f"n_{f}") == 1
        rows = rows.with_columns(__others=pl.when(is_fixed).then("__others").otherwise(others))
    counts = [pl.col(f"n_{f}").first() for f in factors]
    groups = rows.group_by(key, maintain_order=True).agg(
        pl.col("__value").mean().alias("estimate"),
        (pl.col("__centered") * pl.col("__others")).sum().alias("__products"),
        pl.len().alias("__rows"),
        pl.struct(factors).n_unique().alias("__combinations"),
        *counts,
    )
    verify_crossed(groups, factors=factors, by=by)
    # Each row is multiplied by `n - 1` levels of every random factor. In floats, as the number of pairs is large.
    pairs = functools.reduce(
        operator.mul, [pl.max_horizontal(pl.col(f"n_{f}") - 1, 1) for f in factors], pl.col("__rows").cast(pl.Float64)
    )
    is_random = pl.any_horizontal(pl.col(f"n_{f}") > 1 for f in factors)
    variance = pl.when(is_random).then(-pl.col("__products") / pairs)
    return groups.select(*by, "estimate", variance.alias("variance"), *[f"n_{f}" for f in factors])


def verify_unit(score: Score, unit: str) -> None:
    """Check that the unit is a BY condition of the Score."""
    if unit in score.by:
        return
    if unit == score.on or unit in score.across:
        role = "the ON" if unit == score.on else "an ACROSS"
        msg = (
            f"{unit!r} is {role} condition of the task, but the unit must be a BY condition: with ACROSS, every cell "
            f"involves two {unit}s, so they are not independent units. Use `fastabx.bootstrap` instead."
        )
        raise InvalidUnitError(msg)
    msg = f"{unit!r} is not a condition of the task. Its BY conditions are: {score.by}."
    raise InvalidUnitError(msg)


def valid_cells(score: Score, *, symmetric: bool) -> pl.DataFrame:
    """Sorted conditions of the cells of a Score with a valid score, after merging the two directions if asked."""
    cells = symmetrize_cells(score.cells, score.on) if symmetric else score.cells
    support = cells.filter(pl.col("score").is_not_null()).select(cs.exclude("score", "size") - INDEX_COLUMNS)
    return support.sort(support.columns)


def verify_comparable(scores: Sequence[Score], *, unit: str, symmetric: bool) -> None:
    """Check that the unit is a BY condition of every Score, and that they all have the same valid cells.

    The cells are checked before any collapse: every model must average the same ones, e.g. the same contexts per unit.
    """
    for score in scores:
        verify_unit(score, unit)
    reference, *others = (valid_cells(score, symmetric=symmetric) for score in scores)
    if any(cells.columns != reference.columns or not cells.equals(reference) for cells in others):
        msg = (
            "The Scores do not have the same valid cells. They must come from Tasks with the same conditions "
            "and labels, scored with the same constraints."
        )
        raise MismatchedScoresError(msg)


def stack_details(
    scores: Sequence[Score], name: str, *, levels: Sequence[tuple[str, ...] | str], symmetric: bool
) -> pl.DataFrame:
    """Stack the valid details of every Score, with its position in the column ``name``."""
    details = [
        score.details(levels=levels, symmetric=symmetric).with_columns(pl.lit(i, dtype=pl.Int64).alias(name))
        for i, score in enumerate(scores)
    ]
    return pl.concat(details).filter(pl.col("score").is_not_null()).drop("size")


def estimate_mean(
    scores: Score | Sequence[Score],
    *,
    baseline: Score | Sequence[Score] | None = None,
    paired: bool = False,
    unit: str = "speaker",
    levels: Sequence[tuple[str, ...] | str] = (),
    symmetric: bool = False,
) -> pl.DataFrame:
    """Mean ABX error rate of a group of models, or its mean difference with a baseline, and the variance of this mean.

    The variance is that of the estimated mean, not of the error rates: its square root is the standard error, over
    the units and the models. It is unbiased, so it can be slightly negative when the true variance is close to 0.

    Each Score is first collapsed with ``score.details(levels=levels, symmetric=symmetric)``, which averages the
    ``levels`` within each unit (e.g. the contexts within each speaker). With ``E[u, m]`` the resulting error rate of
    the model ``m`` on the unit ``u``, and ``B`` the ones of the baseline, this is :py:func:`crossed_mean` applied to:

    - ``E[u, m]``, for every unit and model, without a baseline;
    - ``E[u, m] - B[u, n]``, for every unit, model and baseline model, with a ``baseline`` of independent models. This
      is the estimator of Schatz et al. (PNAS, Supplementary Materials and Methods 4), with ``symmetric=True`` and the
      contexts as ``levels``;
    - ``E[u, m] - B[u, m]``, for every unit and model, with ``paired=True``: the i-th Scores of both groups
      come from the same model, e.g. from two of its layers. Without it, the variance that the two groups have in
      common would not cancel out, and real differences would be missed.

    The conditions left after ``levels``, besides the unit, define one estimate per group: for instance, one per
    contrast. Averaging the contrast as well in ``levels`` gives a single estimate.

    A single model is treated as fixed: the variance is then conditional on that model. For instance, comparing one
    model to one other gives the variance over units only. Cells with no valid triplet (constraints) are left out.

    The tests are left to SciPy: see :ref:`statistical-tests` for recipes.

    :param scores: The Scores of the models, or a single Score. With the ones of the baseline, they must all have the
        same valid cells, e.g. by being scored on the same Task with the same constraints, so that every model averages
        the same cells within each unit.
    :param baseline: The Scores of the models to subtract, or a single Score.
    :param paired: Whether the i-th Score of ``scores`` and of ``baseline`` come from the same model.
    :param unit: The BY condition whose values are the independent units, e.g. the speakers.
    :param levels: The conditions to average within each unit, as in :py:meth:`.Score.details`. By default, nothing
        is averaged: one estimate per cell left once the unit is set aside.
    :param symmetric: Whether to merge the two directions of each contrast first, as in :py:meth:`.Score.details`.
    :returns: One row per group: the conditions left after ``levels`` besides the unit, ``estimate`` (the mean),
        ``variance`` (of the estimate), and the numbers of units and of models: ``n_<unit>``, ``n_model`` and, for
        independent models, ``n_baseline``.
    """
    models, baselines = ([group] if isinstance(group, Score) else list(group or ()) for group in (scores, baseline))
    if not models or (baseline is not None and not baselines):
        msg = "Each group needs at least one Score."
        raise MismatchedScoresError(msg)
    if paired and len(models) != len(baselines):
        msg = (
            f"`paired=True` compares each model to itself, so `baseline` must have as many Scores as `scores`: "
            f"got {len(baselines)} and {len(models)}."
        )
        raise MismatchedScoresError(msg)
    verify_comparable([*models, *baselines], unit=unit, symmetric=symmetric)
    table = stack_details(models, "__model", levels=levels, symmetric=symmetric)
    if unit not in table.columns:
        msg = f"The unit {unit!r} is averaged over in `levels`: keep it to get the variance over its values."
        raise InvalidUnitError(msg)
    factors = {unit: unit, "__model": "model"}
    by = [c for c in table.columns if c not in {*factors, "score"}]
    if baselines:
        name = "__model" if paired else "__baseline"
        other = stack_details(baselines, name, levels=levels, symmetric=symmetric).rename({"score": "__subtracted"})
        on = [*by, unit, "__model"] if paired else [*by, unit]
        table = table.join(other, on=on, nulls_equal=True).with_columns(pl.col("score") - pl.col("__subtracted"))
        factors |= {name: name.removeprefix("__")}
    # The prefix lets the conditions of the task be named "model" or "baseline".
    return crossed_mean(table, factors=list(factors), by=by).rename({f"n_{f}": f"n_{n}" for f, n in factors.items()})
