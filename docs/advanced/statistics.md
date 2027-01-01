# Statistics { #statistics }

An ABX error rate averages many speakers, and often many trained models. Both are samples: other speakers, or
another training seed, would give another number. fastabx estimates how much, in closed form, for one group
of models or for the difference between two, the way Schatz et al. (2021) do in their *Supplementary Materials and
Methods 4*.

fastabx only provides what is specific to ABX, or not found in standard libraries. The tests themselves, the
p-values and the corrections for multiple comparisons are left to SciPy, as shown in the recipes below.

| You have | Use |
| --- | --- |
| One model, or several training seeds of it | `estimate_mean(scores)` |
| Two groups of models trained independently | `estimate_mean(scores, baseline=others)` |
| The same models in two conditions, such as two layers | `estimate_mean(scores, baseline=others, paired=True)` |
| A table of your own, or other factors | `crossed_mean(table, factors=[...])` |
| Across-speaker tasks, or a statistic that is not a mean | the [bootstrap](bootstrap.md) |

## Error bars

[`fastabx.estimate_mean`][fastabx.estimate_mean] collapses each [`Score`][fastabx.Score] with
[`Score.details`][fastabx.Score.details], which averages the `levels` within each speaker, then averages over the speakers
and the models. It returns this mean as `estimate`, and the unbiased estimator of its variance as `variance`:

```python
from fastabx import estimate_mean

levels = [("prev-phone", "next-phone"), ("#phone", "#phone_b")]
estimate_mean(score, levels=levels)  # one model
# -> estimate, variance, n_speaker, n_model
estimate_mean(scores, levels=levels)  # several training seeds of the same model
```

This is the variance of the estimate, not of the error rates: `sqrt(variance)` is the standard error. With one model,
the estimate is `score.collapse(levels=[*levels, "speaker"])`, and the variance is over speakers. With several models,
it accounts for every source at once: speakers, models, and their interaction.

- The conditions left after `levels`, besides the unit, define one estimate per group. With
  `levels=[("prev-phone", "next-phone")]`, there is one per contrast. Without `levels`, nothing is averaged: there is
  one per cell, the unit set aside.
- `symmetric=True` merges the `(a, b)` and `(b, a)` cells into one contrast, whose error rate is the mean of the two.
  A contrast is dropped where one of its directions does not exist, for instance where `a` has a single item (it
  cannot be both A and X).
- A single model is treated as fixed: the variance is then over speakers only, conditional on that model.
- Every Score must have the same valid cells, typically by being scored on Tasks with the same labels and the
  same constraints, so that every model averages the same contexts within each speaker. Otherwise
  [`MismatchedScoresError`][fastabx.MismatchedScoresError] is raised.
- Being unbiased, the variance can be slightly negative when its true value is close to 0.

The `unit`, `"speaker"` by default, must be a BY condition. When `speaker` is an ACROSS condition, every cell involves
two speakers, which are not independent units: [`InvalidUnitError`][fastabx.InvalidUnitError] is raised.

## Comparing two groups of models

Pass the second group as `baseline` to get the difference of the two error rates. This is the analysis of Schatz et al.:
with `E[u, m]` and `B[u, n]` the error rates of the two groups, the estimate is the mean of `E[u, m] - B[u, n]` over
every speaker `u`, model `m` and baseline model `n`, which are the three factors of the variance.

```python
differences = estimate_mean(
    english_models,  # list of Score, e.g. 10 models trained on American English
    baseline=japanese_models,  # list of Score, e.g. 10 models trained on Japanese
    levels=[("prev-phone", "next-phone")],
    symmetric=True,
)
# -> #phone, #phone_b, estimate, variance, n_speaker, n_model, n_baseline
```

With one model per group, the variance is over speakers only, conditional on the two models: this is the paired
comparison of two models on the same test set.

### Paired models

The models of the two groups must be independent: trained separately. This is not the case when both groups come
from the same models, such as two layers, two checkpoints or two distances. Pass the Scores in the same order and
`paired=True`, to compare each model to itself:

```python
estimate_mean(layer_5, baseline=layer_11, paired=True, levels=[("prev-phone", "next-phone")])
# -> #phone, #phone_b, estimate, variance, n_speaker, n_model
```

Otherwise, what the two conditions of a model have in common is counted as noise. The variance is then too large, and
real differences are missed.

### Testing { #statistical-tests }

`z = estimate / sqrt(variance)` is asymptotically normal, which gives a two-sided p-value. When the variance is
negative (its unbiased estimate can fall below 0: rare with many speakers and models, common with few) or
`null` (no factor with two levels), there is no valid test. Count the comparison as not significant rather than
dropping it, so that a correction for multiple comparisons still covers it:

```python
import numpy as np
import polars as pl
import scipy.stats


def two_sided_p(differences: pl.DataFrame) -> np.ndarray:
    """p-value of each comparison, 1 when its variance is negative or null."""
    z = (differences["estimate"] / differences["variance"].sqrt()).fill_nan(None)
    return 2 * scipy.stats.norm.sf(z.abs().fill_null(0).to_numpy())


p_value = two_sided_p(differences)
differences = differences.with_columns(
    p_value=p_value, p_adjusted=scipy.stats.false_discovery_control(p_value, method="by")
)
```

The normal approximation needs enough speakers *and* models. With few of them, it finds too many significant
differences: in a simulation without any difference, a test at 5% rejects about 15% of the time with 40 speakers and 2
models per group, 7% with 5 models per group and 5% with 10. With one model per group, use the paired t-test over
speakers instead, `2 * scipy.stats.t.sf(z, n_speaker - 1)` with `z` in absolute value.

Use the Benjamini-Yekutieli correction (`method="by"`) rather than Benjamini-Hochberg: comparisons that share
models and test speakers are correlated, and BY is valid under any dependence. Which comparisons to correct
together is up to you; the next section discusses the paper's case.

!!! note
    The paper's equation divides the estimate by the variance. This is a typo: the statistic divides by its
    square root, the standard deviation.

### Robust predictions

Schatz et al. report a contrast as a *robust* prediction when, in each of the 8 combinations of training register
(for both languages) and test register:

1. the difference estimated with models trained on 1/10th of the data is significant after the BY correction,
   always in the same direction;
2. the difference estimated with the models trained on the full data has the same sign and a larger absolute
   value.

The paper does not say which comparisons the correction covers. Two readings are valid:

- **(a) Every contrast in every combination**, 8 x N tests for N contrasts, then require all 8 to be
  significant. This is probably the paper's procedure. It controls the false discovery rate of the 8 x N
  individual tests, and is the more conservative reading.
- **(b) One test per contrast.** Requiring significance in all 8 combinations is an *intersection-union test*:
  its null hypothesis is "no difference in at least one combination", and it keeps its level when each
  combination is tested at that level, with no correction across the 8 (Berger, 1982). The p-value of a contrast
  is then the largest of its 8 p-values, and the correction covers the N contrasts only. It controls the false
  discovery rate of the robust contrasts themselves, which is what the claim needs.

Both take a few lines of polars, with one `estimate_mean` per combination:

```python
levels = [("prev-phone", "next-phone")]  # one comparison per contrast
contrast = ["#phone", "#phone_b"]


def compare_all(english, japanese):
    """Compare the models of each register combination (dicts: combination -> Scores)."""
    return pl.concat(
        [
            estimate_mean(english[r], baseline=japanese[r], levels=levels, symmetric=True).with_columns(
                registers=pl.lit(r)
            )
            for r in combinations
        ]
    )


tenth = compare_all(en_tenth, jp_tenth)
tenth = tenth.with_columns(p_value=two_sided_p(tenth))
tenth = tenth.with_columns(p_adjusted=scipy.stats.false_discovery_control(tenth["p_value"], method="by"))
per_contrast = (
    tenth.join(compare_all(en_full, jp_full), on=[*contrast, "registers"], suffix="_full")
    .group_by(contrast)
    .agg(
        # tested in every combination, with both data sizes, and the criterion 2
        consistent=(pl.len() == len(combinations))
        & (pl.col("estimate").sign().n_unique() == 1)
        & (pl.col("estimate").sign() == pl.col("estimate_full").sign()).all()
        & (pl.col("estimate_full").abs() > pl.col("estimate").abs()).all(),
        significant=(pl.col("p_adjusted") < 0.05).all(),  # (a)
        # (b): 1 when a combination is missing, as the test needs all of them
        p_max=pl.when(pl.len() == len(combinations)).then(pl.col("p_value").max()).otherwise(1.0),
    )
)
# (a) one correction over every contrast and combination
robust_a = per_contrast.filter(pl.col("consistent") & pl.col("significant"))
# (b) one correction over the contrasts
p_contrast = scipy.stats.false_discovery_control(per_contrast["p_max"], method="by")
robust_b = per_contrast.filter(pl.col("consistent") & pl.Series(p_contrast < 0.05))
```

With a single full-data model per language, the full-data comparison is conditional on those two models, and only
its estimate is used, as in the paper.

Berger, R. L. (1982). Multiparameter hypothesis testing and acceptance sampling. *Technometrics*, 24(4), 295-300.

## Crossed designs in general

[`fastabx.crossed_mean`][fastabx.crossed_mean] is what `estimate_mean` is built on. It takes a long table holding one
value for every combination of some *factors*, such as every speaker x model, and returns its mean and the unbiased
estimator of the variance of that mean. Use it for a table that does not come from `Score`, or for other factors:

```python
from fastabx import crossed_mean

crossed_mean(table, factors=["speaker", "model"], value="score", by=["#phone", "#phone_b"])
# -> #phone, #phone_b, estimate, variance, n_speaker, n_model
```

The levels of each factor are treated as independent samples of a population: speakers drawn from all
speakers, models from all the models the training procedure could produce. The mean is then a generalized
U-statistic. `by` gives independent groups, each with its own mean and variance.

- With a single factor, the variance is the usual `var(ddof=1) / n`.
- A factor with a single level (one model) is treated as fixed: the variance is then conditional on that level.
  It is `null` when every factor has a single level.
- The table must be *fully crossed*: one value for every combination of the factors, in each group. Otherwise
  [`InvalidDesignError`][fastabx.InvalidDesignError] is raised.

!!! warning
    Each value must belong to a single level of each factor, which cannot be checked from the table. Do not use it on
    the details of an across-speaker task: each row then depends on all the speakers, and the variance is
    underestimated.

## Closed form or bootstrap?

For a mean over speakers, as every `collapse` is, the closed form is exact, deterministic and immediate: prefer
it. The bootstrap of a crossed design overestimates the variance, and resampling only the speakers misses the
variance due to model training. Use the [bootstrap](bootstrap.md) for statistics that are not a mean (medians,
correlations with behavioural data, rankings) and for across-speaker tasks.
