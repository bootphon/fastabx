# Performance and memory { #performance }

fastabx keeps the dataset in memory on a single device. The large scoring intermediates are split into chunks
of bounded size. This page describes what is allocated, when, and which knob to turn when it does not fit.

## Where the data lives

A [`Dataset`][fastabx.Dataset] loads all the features at once, into a single tensor on one device: CUDA if a GPU is
visible, CPU otherwise. Every constructor takes a `device` argument to choose another one.

```python
from fastabx import Dataset

dataset = Dataset.from_item(item, features, 50)  # CUDA if available
dataset = Dataset.from_item(item, features, 50, device="cpu")  # forced on CPU
dataset = Dataset.from_item(item, features, 50, device="cuda:1")  # second GPU
```

The tensor holds the frames of every token: its size is
`total number of frames × dimension × element size` (4 bytes in float32, 8 in float64). Constructors preserve
the source dtype unless `dtype=...` requests a conversion. [`Dataset.from_item`][fastabx.Dataset.from_item] stores
each frame once, even when it belongs to several tokens, as with overlapping triphones. The 160 thousand triphones of
LibriSpeech dev-clean, at 50 Hz and 768 dimensions, take 2.3 GB.
Ten times that is probably too large for your GPU: the fix is either `device="cpu"`, or pooling (see below).

Scoring never modifies this tensor nor copies it as a whole, so the same dataset can be scored with several distances,
in any order. The `"angular"` and `"cosine"` distances L2-normalize the frames they compare, each time they are read.
This only takes memory for a copy of the sequences that are being compared. The small groups scored many at a time on
GPU read the same frames over and over: the norm of each frame is computed once instead, and stored as a single number.

## While scoring

Cells are not scored one by one. Cells that share the same X and A sets are gathered into a group and scored
together, so each pair of sequences is compared once instead of once per cell it appears in.

**On GPU, small groups** are scored many at a time. A subsampled triphone task has hundreds of thousands of groups of a few
pairs each, and launching the computation of each one would cost much more than the computation itself. The pairs of
many groups are listed together, sorted by length, and compared in blocks of at most `FASTABX_MAX_LATTICE_ELEMENTS`
frame distances, 32768 frames on each side, `FASTABX_GATHER_CHUNK_ROWS` pairs and `FASTABX_MAX_SCORE_CHUNK_ROWS` pairs.
This applies to the groups of at most 1024 pairs, with a built-in distance and without
[`Constraints`][fastabx.Constraints].

**Groups that compare many of the same sequences** share one matrix of distances, on any device. All the groups of a
speaker, or of a pair of speakers, compare the same sequences when the context is ignored: they become a single
computation. It is split into blocks of sequences of similar lengths, so that little time is spent on padding. The
groups that share a matrix agree on every BY and ACROSS condition, or on all of them but one. In the second case the
matrix has distances that no group needs, at most 5 times as many as the others, and it is only used when this should
cost less than launching the groups one by one. This is how the many small groups of a triphone task are scored across
speakers with a custom distance on GPU, and with any distance on CPU. A matrix covers at most 2<sup>25</sup> pairs of sequences or so, unless a single group is larger.

**The other groups** are scored one by one. A group with
`nx` X, `na` A and `nb` B in total goes through three steps.

**Gathering.** The rows of many small groups are read and padded in a single call to the accessor, up to
`FASTABX_GATHER_CHUNK_ROWS` rows and 32768 frames, padding included. A larger group, or a matrix shared by several
groups, is read by blocks within the same limits.

**Distances.** Comparing `n` sequences of at most `s` frames against `m` sequences of at most `t`
frames builds a frame-level lattice of `n × m × s × t` distances, which an [alignment](../api.md#alignment) then
reduces to one distance per pair. The comparisons are split, on both the X side and the target side, so that
no lattice exceeds `FASTABX_MAX_LATTICE_ELEMENTS` elements nor `FASTABX_MAX_SCORE_CHUNK_ROWS`
target rows. Lower the first on an out-of-memory error. The alignment may allocate buffers of its own, of the
same order as the lattice.

**Counting.** The ABX decisions are counted without building the `nx × na × nb` triplets: each row of X-to-A
distances is sorted once, and every B is located in it by binary search. On GPU, small groups are counted many at a time
by sorting the list of all their pairs instead, including the ones that share a matrix. With [`Constraints`][fastabx.Constraints],
the triplets are compared in chunks of 2<sup>24</sup>. The constraints are evaluated once per distinct combination
of the labels they use, not once per triplet.

What is not split: the dataset itself, and the `nx × (na + nb)` matrix of sequence distances of a group, which is
proportional to the number of pairs rather than of triplets.
`FASTABX_REDUCTION_FLUSH_COLS` caps how many per-B counts are kept before they are reduced to cell scores.
These variables are described in [Performance tuning](../api.md#perf-env).

## What dominates the runtime

Three quantities, in decreasing order of how often they matter:

**The number of triplets.** It grows with the product of the cell sizes, so a handful of large cells can cost
more than thousands of small ones. This is what the [`Subsampler`][fastabx.Subsampler] is for:

```python
from fastabx import Subsampler, Task

subsampler = Subsampler(max_size_group=10, max_x_across=5)
task = Task(dataset, on="#phone", by=["prev-phone", "next-phone"], across=["speaker"], subsampler=subsampler)
```

**The sequence lengths.** The lattice is quadratic in them, and dynamic time warping then runs over it.

**The alignment.** DTW is an efficient C++ extension but it is still work, which can be skipped via pooling.

## Pooling

[`pool_dataset`][fastabx.pool_dataset] collapses each token to a single vector, so every sequence has one frame:

```python
from fastabx import pool_dataset

pooled = pool_dataset(dataset, "mean")
```

When it is acceptable for your evaluation, it is the single biggest speedup available.

## Progress and measurement

Both long phases show a progress bar: building the dataset, and scoring the cells. Pass `progress=False` to
the [`Dataset`][fastabx.Dataset] constructors, to [`Score`][fastabx.Score], or to
[`zerospeech_abx`][fastabx.zerospeech_abx] to silence them in a pipeline; the CLI takes `--quiet`. Setting
`TQDM_DISABLE` hides every bar whatever the arguments say.

Building the [`Score`][fastabx.Score] is where the computation happens; it runs eagerly in the constructor.
[`Score.collapse`][fastabx.Score.collapse] and [`Score.details`][fastabx.Score.details] only aggregate numbers that
already exist.
