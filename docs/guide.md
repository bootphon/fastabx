# User guide

If you are coming from ABXpy or Libri-light / ZeroSpeech 2021 ABX, see [this page](advanced/comparison.md).<br>
If you want to reproduce experiments from the paper, see: <https://github.com/mxmpl/fastabx-paper>.

## Quickstart

Simple example where the representations are points drawn from two Gaussians, and the category
to discriminate is which Gaussian a point came from:

```python
import numpy as np
from fastabx import Dataset, Score, Task

rng = np.random.default_rng(0)
features = np.concatenate([rng.normal(0, 1, (50, 8)), rng.normal(2, 1, (50, 8))])
labels = {"phone": ["a"] * 50 + ["b"] * 50, "speaker": ["s1", "s2"] * 50}

dataset = Dataset.from_numpy(features, labels)  # What to compare
task = Task(dataset, on="phone", by=["speaker"])  # Which triplets to build
score = Score(task, "euclidean")  # How to compare them

print(score.collapse(levels=["speaker"]))
# 0.03059999999999999
```

- [`Dataset`][fastabx.Dataset] holds the labels and gives access to the representations.
- [`Task`][fastabx.Task] turns the ON, BY and ACROSS conditions into [`Cell`][fastabx.Cell] objects. `on="phone"`
  asks for the discriminability of one phone against another, `by=["speaker"]` compares only within a speaker.
- [`Score`][fastabx.Score] computes the ABX of every cell, and [`collapse`][fastabx.Score.collapse] averages them into
  a single number.

That number is an **ABX error rate**, not an accuracy: lower is better, chance level is 0.5, and the 3% above
means the two Gaussians are well separated.

To run this on speech instead, keep the `Task` and `Score` lines and build the dataset from an item file and a
directory of features. [Item files](items.md) describes that file, and lists the
[ready-made ones](items.md#item-downloads) of the ZeroSpeech challenges.

## Python API

The library provides one function that can be used out of the box: [`zerospeech_abx`][fastabx.zerospeech_abx].
This function computes the triphone or phoneme ABX, similarly as in past ZeroSpeech challenges.
It is also available through a [command line interface](#cli).

```python
from fastabx import zerospeech_abx

item, features, frequency = "./triphone-dev-clean.item", "./hubert-l11-dev-clean", 50
abx_error_rate = zerospeech_abx(
    item,
    features,
    max_size_group=10,
    speaker="within",
    context="within",
    distance="angular",
    frequency=frequency,
    seed=0,
)
print(abx_error_rate)
# 0.033761826954136244
```

The main interface of the library consists of three classes: [`Dataset`][fastabx.Dataset], [`Task`][fastabx.Task],
and [`Score`][fastabx.Score]. The [`Dataset`][fastabx.Dataset] is a simple wrapper to the underlying corpus: it is
made of labels and of a way to access the representations. We provide several class methods to create a Dataset from
arrays, CSV files, or using an item file and a function to extract representations.

```python
from fastabx import Dataset

item, features, frequency = "./triphone-dev-clean.item", "./hubert-l11-dev-clean", 50
dataset = Dataset.from_item(item, features, frequency)
```

The item file lists the tokens to compare and their labels, and the `#file` column of each token must be the
path of its feature file relative to the root directory, without the extension. [Item files](items.md) covers the
format, the required columns, [how the features are matched](items.md#matching-features) and the `frequency`
argument.

When the labels and the features both live in a single table (a CSV file, or a polars or pandas DataFrame),
use [`Dataset.from_dataframe`][fastabx.Dataset.from_dataframe] and point `feature_columns` at the columns holding the
features.

```python
import polars as pl
from fastabx import Dataset

df = pl.DataFrame(
    {
        "label": ["a", "a", "b", "b"],
        "x": [0.1, 0.2, 1.0, 1.1],
        "y": [0.0, 0.1, 0.9, 1.2],
    }
)
dataset = Dataset.from_dataframe(df, feature_columns=["x", "y"])
```

The ABX [`Task`][fastabx.Task] is built given a [`Dataset`][fastabx.Dataset] and the ON, BY and ACROSS conditions.
It efficiently pre-computes all cell specifications using the lazy operations of the Polars library.
The [`Task`][fastabx.Task] is an iterable where each member is an instance of a [`Cell`][fastabx.Cell].
A [`Cell`][fastabx.Cell] contains all instances of $a$, $b$, and $x$ that satisfy the specified
conditions for a particular value.

```python
from fastabx import Task

task = Task(dataset, on="#phone", by=["next-phone", "prev-phone", "speaker"])

print(len(task))
# 117927
print(task[0])
# Cell(
#         ON(#phone_ax = AO, #phone_b = IH)
#         BY(next-phone_abx = NG)
#         BY(prev-phone_abx = L)
#         BY(speaker_abx = 6295)
# )
```

To control the size and number of cells, a [`Task`][fastabx.Task] can be instantiated with an additional
[`Subsampler`][fastabx.Subsampler]. Two subsamplers implement the two subsampling methods done in Libri-Light.
First, the [`SizeSubsampler`][fastabx.SizeSubsampler] caps the number of $a$, $b$ and $x$ independently in each cell.
Second, when ACROSS conditions are specified, the [`AcrossGroupSubsampler`][fastabx.AcrossGroupSubsampler] limits the
number of distinct observed combinations of ACROSS values that $x$ can take for each fixed (A, B) group. With several
ACROSS columns, complete tuples are sampled. Subsamplers are chained with `+`, and
[`librilight_subsampler`][fastabx.librilight_subsampler] chains both as in Libri-Light (`max_x_across`, then
`max_size_group`).

```python
from fastabx import Task, librilight_subsampler

task = Task(dataset, on="#phone", by=["next-phone", "prev-phone"], across=["speaker"])
print(len(task))
# 5437695

subsampler = librilight_subsampler(seed=0, max_size_group=10, max_x_across=5)
# Same as AcrossGroupSubsampler(seed=0, size=5) + SizeSubsampler(seed=0, size=10)
task = Task(
    dataset,
    on="#phone",
    by=["next-phone", "prev-phone"],
    across=["speaker"],
    subsampler=subsampler,
)
print(len(task))
# 1346484
```

Once the task is built, the actual evaluation is conducted using the [`Score`][fastabx.Score] class.
A [`Score`][fastabx.Score] is instantiated with the [`Task`][fastabx.Task] and the name of a distance (such as
"angular", "euclidean", etc.). After the scores of each [`Cell`][fastabx.Cell] have been computed, they can be
aggregated using the [`collapse`][fastabx.Score.collapse] method. The user can either obtain a final score by
weighting according to cell size (using `weighted=True`), or they can aggregate by averaging across subsequent
attributes (with `levels=...`).

```python
from fastabx import Score

score = Score(task, "angular")
abx_error_rate = score.collapse(levels=[("prev-phone", "next-phone"), "speaker"])
print(abx_error_rate)
# 0.04037150632966727
```

## CLI

This package also provides a command line interface, a simple wrapper that exposes the
[`zerospeech_abx`][fastabx.zerospeech_abx] function.

```python exec="true" result="console"
import os

os.environ["COLUMNS"] = "100"  # Width of the help message, independent of the terminal building the docs.
os.environ["NO_COLOR"] = "1"  # Python 3.14 argparse would otherwise color it with ANSI codes.

from fastabx.__main__ import build_parser

print("$ fastabx --help")
print(build_parser().format_help())
```

Every reported score is an ABX **error rate** in the interval 0 to 1: lower is better and chance is 0.5.

## Motivation

1. Simple and generic API
2. As fast as possible

This library aims to be as clear and minimal as possible to make its maintenance easy, and the code readable and
quick to understand. It should be easy to incorporate different components into one's personal code, and not just
use it as a black box.

At the same time, it must be as fast as possible to calculate the ABX, both in forming triplets and calculating the
distances themselves, while offering the possibility to use any configuration of ON, BY, and ACROSS conditions.

The idea of creating yet again a new ABX library comes from the realization that the
[polars library](https://github.com/pola-rs/polars) efficiently and easily solves the difficulties associated with
creating triplets.

We can write the creation of the triplets as some "join" and "select" operations on dataframes, then some "filter"
for subsampling. With polars, the full query is built lazily and then processed end-to-end. The backend will run
several optimizations for us, and can even run on GPU. We don't have to worry anymore about how to built the triplets
in a clever manner.

The computation of the distances is similar as what is done in
[Libri-Light](https://github.com/facebookresearch/libri-light/tree/main/eval) and
[ZeroSpeech 2021](https://github.com/zerospeech/libri-light-abx2). The distances functions have been modified to be
more memory efficient by avoiding large broadcastings. The important change is that now the DTW is computed with a
PyTorch C++ extension, with CPU (using OpenMP) and CUDA backends. The speedup is most noticeable on large cells,
such as those obtained when running the Phoneme ABX without context conditions.
