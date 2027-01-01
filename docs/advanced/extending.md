# Extending fastabx { #extending }

The pipeline is meant to be taken apart, each of its pieces can be replaced without touching the others.
This page goes through the extension points, from the most to the least common.

## Pooling: one vector per token

By default a token is a sequence of frames, and comparing two tokens requires an alignment.
[`pool_dataset`][fastabx.pool_dataset] collapses each token into a single vector instead:

```python
from fastabx import Dataset, Score, Task, pool_dataset

dataset = Dataset.from_item(item, features, 50)
pooled = pool_dataset(dataset, "mean")  # or "hamming"

task = Task(pooled, on="#phone", by=["speaker"])
print(Score(task, "angular").collapse(levels=["speaker"]))
```

`"mean"` averages the frames; `"hamming"` averages them under a Hamming window, giving less weight to the
boundary frames, which are the ones most contaminated by the neighbouring units. The result is a
[`PooledDataset`][fastabx.PooledDataset], usable anywhere a [`Dataset`][fastabx.Dataset] is. Since every sequence now
has a single frame, the alignment is bypassed entirely, see [Performance and memory](performance.md).

## Custom alignments

A [`Distance`][fastabx.Distance] compares individual frames and produces an `(n1, n2, s1, s2)` cost tensor. An
[`Alignment`][fastabx.Alignment] reduces it to one distance per pair of sequences. Dynamic time warping is the
only one shipped, but it is just a dynamic program over the lattice, and so is the edit distance for example:

```python
from torch import Tensor
from fastabx import Score


def edit(cost: Tensor, sx: Tensor, sy: Tensor, *, symmetric: bool) -> Tensor:
    """Reduce a (n1, n2, s1, s2) lattice to the (n1, n2) distances between sequences."""
    ...  # your dynamic program


score = Score(task, "identical", alignment=edit)
```

Two rules an implementation has to respect:

- **Normalize by the length of the alignment path.** The ABX decision compares a X-to-A distance against a
  X-to-B distance; an unnormalized distance would systematically favour the shorter pair.
- **Read only the `(sx[i], sy[j])` sub-block of each pair.** Everything beyond those lengths is padding.

## Custom subsampling { #custom-subsampling }

The [`Subsampler`][fastabx.Subsampler] chains the two rules of Libri-Light. Each of them is also available separately:
[`AcrossGroupSubsampler`][fastabx.AcrossGroupSubsampler] limits the number of X for given A and B, and
[`SizeSubsampler`][fastabx.SizeSubsampler] limits the size of A, B and X. Subsamplers are chained with `+`, and applied
from left to right.

To write your own, subclass [`BaseSubsampler`][fastabx.BaseSubsampler] and implement `__call__`. This one keeps a random
subset of the cells:

```python
import polars as pl
from fastabx import BaseSubsampler, CellIndices, SizeSubsampler, Task


class RandomCells(BaseSubsampler):
    """Keep at most ``size`` cells."""

    def __init__(self, size: int, seed: int = 0) -> None:
        self.size = size
        self.seed = seed

    def __call__(self, indices: CellIndices) -> CellIndices:
        keep = pl.int_range(pl.len()).shuffle(self.seed) < self.size
        return CellIndices(indices.cells.filter(keep), indices.groups)


subsampler = RandomCells(10_000) + SizeSubsampler(10)
task = Task(dataset, on="#phone", by=["speaker"], subsampler=subsampler)
```

A subsampler receives and returns a [`CellIndices`][fastabx.CellIndices], made of two polars LazyFrames:

- `cells` has one row per cell: its conditions, named as in `Task.cells` (`#phone`, `#phone_b`, `speaker`, ...), and
  the numbers `group_a`, `group_b` and `group_x` of its three groups of datapoints.
- `groups` has one row per group: its number `group`, and `index`, the list of its datapoints, as row indices into
  `Dataset.labels`.

The same group is used by many cells, and it is stored only once. This is what makes subsampling fast, even with
millions of cells. Change `cells` to choose which cells to keep, and `groups` to choose which datapoints to keep. For
example, to keep at most `size` datapoints of each speaker in each group, in a task that ignores the speakers:

```python
class SizePerLabel(BaseSubsampler):
    """Keep at most ``size`` datapoints for each value of a label, in each group."""

    def __init__(self, labels: pl.Series, size: int, seed: int = 0) -> None:
        self.labels = labels.alias("label").to_frame().lazy().with_row_index("index")
        self.size = size
        self.seed = seed

    def __call__(self, indices: CellIndices) -> CellIndices:
        groups = (
            indices.groups.explode("index", empty_as_null=False)
            .join(self.labels, on="index", how="left", maintain_order="left")
            .filter(pl.int_range(pl.len()).shuffle(self.seed).over("group", "label") < self.size)
            .group_by("group", maintain_order=True)
            .agg("index")
        )
        return CellIndices(indices.cells, groups)

    def description(self) -> str:
        return f"maximal number of datapoints per label: {self.size}"


task = Task(dataset, on="#phone", subsampler=SizePerLabel(dataset.labels["speaker"], 5))
```

`description` is optional: it is the text displayed with the task, by default the name of the class.

A few rules to respect:

- **Keep all the columns**, and keep the numbers in `group` unique. Duplicates make polars fail with
  `join keys did not fulfill m:1 validation`.
- **Leave enough datapoints.** Each group used by a cell needs at least one. Without ACROSS conditions, A needs at least
  two, since a token is never compared with itself.
- **Without ACROSS conditions, A and X are the same group.** They have to remain the same: if you change
  `group_a`, change `group_x` too.
- **Preserve the order of the rows**, with `maintain_order` in joins and group-bys. Polars does not do it by default, and
  the same seed would then select different items from one run to the next.

The [`Task`][fastabx.Task] raises an [`InvalidSubsamplingError`][fastabx.InvalidSubsamplingError] if there are not
enough datapoints or if A and X differ when they should not.

Since a group is shared, its datapoints are the same in all the cells that use it, whether as A, B or X. To
treat X differently, add new groups to `groups`, with new numbers, and use them in `group_x`.

Subsampling selects cells and datapoints, not individual triplets: for this, use
[constraints](#constraints-on-triplets).

## Hand-built triplets

When the triplets you want cannot be expressed as ON, BY and ACROSS conditions, build the cells yourself and
hand them to [`Task.from_cells`][fastabx.Task.from_cells]. The DataFrame needs three columns: `index_a`, `index_b` and
`index_x`, each a list of row indices into `Dataset.labels`.

```python
import polars as pl
from fastabx import Score, Task

cells = pl.DataFrame(
    {
        "index_a": [[0, 2, 4]],
        "index_b": [[1, 3, 5]],
        "index_x": [[0, 2, 4]],
    }
)
task = Task.from_cells(dataset, cells, is_symmetric=True)
print(Score(task, "euclidean").collapse(weighted=True))
```

The cells are displayed by their position and their sizes. To give them more telling names, add a `header` and a
`description` column of strings.

`is_symmetric` says whether A and X are the same set. When it is `True`, `index_a` and `index_x` must
be equal row by row: scoring drops the diagonal of the distance matrix to avoid comparing a token with itself,
and that only makes sense if the two lists are the same, in the same order. Everything is checked up front,
and a violation raises [`PrecomputedCellsError`][fastabx.PrecomputedCellsError].

One limitation: such a task has no condition columns, so [`Score.collapse`][fastabx.Score.collapse] needs
`weighted=True` rather than `levels`.

## Constraints on triplets

Conditions operate at the level of cells. To filter *inside* a cell — excluding triplets where A and X come
from the same speaker, for instance — pass [`Constraints`][fastabx.Constraints] to the [`Score`][fastabx.Score].
They are polars expressions over the labels of the three members of a triplet, suffixed with `_a`, `_b` and `_x`.
[With constraints](../examples/constraints.md) covers this in full.

## Scoring a single cell

[`abx_on_cell`][fastabx.abx_on_cell] is the primitive underneath everything else: it takes one
[`Cell`][fastabx.Cell] and returns its ABX error rate. Useful to build your own loop over cells.

```python
from fastabx import Task, abx_on_cell

task = Task(dataset, on="#phone", by=["speaker"])
print(abx_on_cell(task[0], "euclidean"))
```

It gives the same result as [`Score`][fastabx.Score] on that cell, up to rounding.

## Custom accessors

`Dataset.accessor` is typed as the [`Accessor`][fastabx.Accessor] protocol. The implementation that ships with
fastabx, [`InMemoryAccessor`][fastabx.InMemoryAccessor], holds every feature in one tensor; anything satisfying the
protocol can take its place, for example a memory-mapped store, a lazy reader, or a decoder that reconstructs features
on demand:

```python
import numpy as np
import torch

from fastabx import Batch, Dataset


class MyAccessor:
    device: torch.device

    def __len__(self) -> int: ...
    def lengths(self, indices) -> np.ndarray: ...
    def batched(self, indices) -> Batch: ...


dataset = Dataset(labels=labels, accessor=MyAccessor(...))
```

Those four members are all that fastabx needs. The features are only read through `lengths` and `batched`, both
called with an array or a list of indices, so those two are the ones that have to be fast; `batched` is where a
lazy implementation would do its I/O, gathering many indices at once. Indices are the row numbers of
`Dataset.labels`: item `i` of the accessor describes row `i`.

An accessor returns its features as they are, whatever the distance: the `"angular"` distance normalizes the frames
it compares by itself.

## Custom distances

A [`Distance`][fastabx.Distance] is any callable taking two batches of representations and returning their pairwise
frame-level distances as an `(n1, n2, s1, s2)` lattice. Like an alignment, it can be passed wherever the
name of a built-in distance is accepted, to [`Score`][fastabx.Score] and to [`abx_on_cell`][fastabx.abx_on_cell]:

```python
import torch
from torch import Tensor
from fastabx import Score


def manhattan(a1: Tensor, a2: Tensor) -> Tensor:
    """Frame-level L1 distance, as a (n1, n2, s1, s2) lattice."""
    n1, s1, d = a1.size()
    n2, s2, _ = a2.size()
    lattice = torch.cdist(a1.view(n1 * s1, d), a2.view(n2 * s2, d), p=1)
    return lattice.view(n1, s1, n2, s2).transpose(1, 2)


score = Score(task, manhattan)
```

The two batches are `(n, s, d)` tensors, padded to a common length `s`; the alignment that consumes the
lattice is the one that knows the real lengths and reads only the valid sub-block of each pair. A custom distance
receives the features exactly as they are. If it requires normalization, perform it inside the callable, without
mutating its inputs. Functions, callable objects and callable dataclass instances are accepted.

Distance and alignment outputs may use a different floating dtype from the features; chunked scoring preserves
that dtype. Return a consistent dtype and device across calls and make each pair's result independent of the
other pairs in the batch, so changing the chunk size does not change the mathematical result.
