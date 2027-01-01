# Bootstrap { #bootstrap }

An ABX score is an estimate, and like any estimate it comes with sampling error. The bootstrap quantifies
that error by collapsing the task on many resamples of the data, giving you a distribution, and so a
confidence interval, alongside the point estimate.

Two things can be resampled, and they answer different questions:

- **Tokens**, the items inside each cell: *how much would the score move with other recordings of the same
  speakers?* The speakers, contexts and phones are held fixed.
- **Categories**, the values of a condition such as the speakers: *how much would the score move with other
  speakers?*

## Basic usage

Resampling speakers needs no extra scoring. Pass the conditions to resample to
[`fastabx.bootstrap`][fastabx.bootstrap]:

```python
import numpy as np
import polars as pl

from fastabx import Dataset, Score, Task, bootstrap

dataset = Dataset.from_item("./triphone-dev-clean.item", "./hubert-l11-dev-clean", frequency=50)
task = Task(dataset, on="#phone", by=["speaker"])
score = Score(task, "angular")
levels = [("#phone", "#phone_b"), "speaker"]

replicates = bootstrap(score, levels=levels, resample=["speaker"], n_replicates=1000, seed=0)
print(score.collapse(levels=levels))  # the point estimate
print(np.nanpercentile(replicates["score"], [2.5, 97.5]))  # 95% percentile interval
```

Resampling tokens needs the distances, so it is done while scoring: use a
[`BootstrapScore`][fastabx.BootstrapScore] instead of a [`Score`][fastabx.Score], then collapse the replicates the
same way. It is a `Score` like any other, with the same point estimate, that also has token replicates. To resample
categories only, use a plain `Score`.

```python
from fastabx import BootstrapScore

score = BootstrapScore(task, "angular", n_replicates=200, seed=0)
replicates = bootstrap(score, levels=levels)
```

In both cases each replicate is averaged with the same logic as [`Score.details`][fastabx.Score.details], and `levels`
has the same meaning. The result is a DataFrame with a `replicate` and a `score` column, so you can compute whatever
summary you want (`replicates["score"].std()`, ...). The score of a replicate left with no valid cell is `null`. To get
the distribution of `score.collapse(weighted=True)`, pass `weighted=True` instead of `levels`.

### Per-group replicates

The conditions that are not in `levels` are left in the output, with one score per group and replicate. The `levels`
above have all the conditions of the task, hence a single score per replicate. Leave the contrast out to get the
replicates of every contrast. This is what statistics other than a plain mean need: a median over contrasts, a
correlation with per-contrast behavioural data, or one interval per contrast.

```python
score = Score(task, "angular")  # no token replicates: resample the speakers only
per_contrast = bootstrap(
    score,
    levels=["speaker"],
    symmetric=True,  # merge (a, b) and (b, a), as in Score.details
    resample=["speaker"],
    n_replicates=1000,
)
# One 95% interval per contrast
per_contrast.group_by("#phone", "#phone_b").agg(
    low=pl.col("score").quantile(0.025), high=pl.col("score").quantile(0.975)
)
```

Every resampled condition must be averaged over in `levels`: a speaker left in the output would lose how many
times it was drawn.

The draws only depend on the seed, so two models collapsed with the same seed see the same speakers in each
replicate. Joining their details on the conditions and `replicate` gives a paired comparison:

```python
score_1, score_2 = Score(task, "angular"), Score(task, "euclidean")
kwargs = dict(levels=["speaker"], symmetric=True, resample=["speaker"], n_replicates=1000, seed=0)
paired = bootstrap(score_1, **kwargs).join(
    bootstrap(score_2, **kwargs), on=["#phone", "#phone_b", "replicate"], suffix="_2"
)
difference = paired.with_columns(delta=pl.col("score") - pl.col("score_2"))
```

## Which one should I use?

Resample the **highest random level only**. Usually that means the speakers.

The token variability is already part of the spread between speakers: each speaker's score is computed from
its own tokens. Resampling speakers therefore already accounts for the tokens, and resampling both counts
the token variability twice and overestimates the variance. Passing `resample` with a
`BootstrapScore` is allowed, but emits a [`NestedBootstrapWarning`][fastabx.NestedBootstrapWarning].

Resampling tokens alone is the right choice when the speakers are fixed by design, for instance to compare
two models on a fixed benchmark.

!!! note
    If the statistic you care about is a mean over speakers (and [`Score.collapse`][fastabx.Score.collapse] is), its variance
    can also be computed exactly, without any resampling. The bootstrap is most useful for statistics that are
    not means (medians, maxima, ratios, rankings, or correlations with behavioural data) and for across-speaker
    tasks.

## What gets resampled

### Categories

A category drawn `k` times counts as `k` distinct categories with identical cells, and a category that was
not drawn drops out of the average. Nothing is rescored: only the weights of the collapse change.

Every column of a condition shares the same draw. A cell involving two values of the same condition, such as
the `#phone`/`#phone_b` contrast, or the `speaker`/`speaker_x` pair of an across task, weighs
`w(a) * w(b)`. A value is never paired with one of its own copies, so with very few phones, a replicate that
draws a single phone several times has no contrast left and is `null`.

The draws only depend on `seed` and on the name of the condition. Two scores collapsed with the same seed
see the same speakers in each replicate: the difference of their bootstrap distributions, replicate by
replicate, is a paired comparison.

Resampling several *crossed* conditions at once, such as speakers and contexts, overestimates the variance,
because their interaction gets counted more than once.

### Tokens

Each replicate redraws every group of items with replacement, keeping its size. A group is made of the items
sharing the same `on`/`by`/`across` labels: exactly the groups the cells are built from. This is a
*stratified* bootstrap: the design of the task is held fixed and only the tokens inside it are resampled.

Groups are resampled **once per replicate, not once per cell**. Cells that share a group (the A of the
`(a, b)` cell are the B of the `(b, a)` cell, and every `(a, *)` cell of a given speaker has the same A)
therefore see the same resampled tokens within a replicate. That is what makes the replicate a
coherent "what if I had collected a different sample of tokens" scenario, rather than an independent
perturbation per cell that would ignore the correlation between cells built on the same tokens.

A replicate is one weight per item, *how many times it was drawn*, rather than a list with repeats. All the
replicates are therefore counted from the distances of the point estimate. When the alignment dominates
the cost (variable-length items with DTW), adding replicates is cheap. With pooled or single-frame features,
the distance is cheap and the replicates dominate instead: expect a cost that grows with `n_replicates`.

The draw of a group only depends on the seed and on its items. Two [`BootstrapScore`][fastabx.BootstrapScore] built
with the same seed and number of replicates resample their common groups identically, which makes comparisons paired.

## Caveats

**The groups must be complete.** With `max_size_group` in the [`Subsampler`][fastabx.Subsampler], or with a
[`SizeSubsampler`][fastabx.SizeSubsampler], a cell only holds a few items of each group, so resampling them would
measure the variability *of the subsample*, not of the data. [`BootstrapScore`][fastabx.BootstrapScore] raises a
[`BootstrapGroupsError`][fastabx.BootstrapGroupsError] if any group is not complete. Category
resampling with a plain `Score` is not affected.

Subsampling the *cells* is fine, since it leaves the groups as they are. This is what `max_x_across` does, and it is
the way to make a large across task affordable. The chosen cells are then part of the design, and held fixed:

```python
from fastabx import Subsampler

subsampler = Subsampler(max_size_group=None, max_x_across=5)
task = Task(dataset, on="#phone", by=["next-phone", "prev-phone"], across=["speaker"], subsampler=subsampler)
score = BootstrapScore(task, "angular", n_replicates=200, seed=0)
```

**The groups must not overlap.** This is always the case, except with hand-built cells
([`Task.from_cells`][fastabx.Task.from_cells]) that use the same item in different `index_a`, `index_b` or `index_x`
lists. There is then no single way to draw that item, and a
[`BootstrapGroupsError`][fastabx.BootstrapGroupsError] is raised.

**Tiny cells give degenerate token replicates.** A cell with only two A items draws the same item twice half
the time, leaving no valid `x != a` pair. Those replicates are `nan` and skipped by the collapse, in the
same way constrained cells with no valid triplet are. Tasks made of very small cells, typically the "across"
condition, therefore need more replicates to reach a given precision.

**Constraints restrict the triplets of every replicate.** With [`Constraints`][fastabx.Constraints], a replicate reweights
the valid triplets of each cell and ignores the others, so a cell with no valid triplet stays `nan`. A cell can
also lose all its valid triplets in some replicates only. Counting the valid triplets doubles the work spent on
the replicates, but not on the distances, which are still computed once.

## Memory

While scoring, the draws take `2 * n_replicates * len(dataset.labels)` bytes on the device of the dataset. The
scores and sizes of the replicates of every cell then take `16 * n_replicates * num_cells` bytes on CPU. A task with
100 000 cells and 200 replicates therefore holds about 320 MB of replicates. Reduce `n_replicates` if that is too much.

Both the scoring and the collapse process the replicates in chunks bounded by `FASTABX_BOOTSTRAP_CHUNK_ELEMS` (see
[Performance tuning](../api.md#perf-env)).
