# API reference

::: fastabx.zerospeech_abx
    options:
      heading_level: 2

## Standard classes and functions

The `from_item*` constructors of the [`Dataset`][fastabx.Dataset] all take an item file, as described in
[Item files](items.md).

::: fastabx.Dataset
    options:
      members:
        - labels
        - accessor
        - normalize_
        - from_dataframe
        - from_item
        - from_item_with_times
        - from_item_and_units
        - from_numpy

::: fastabx.InMemoryAccessor
    options:
      members: false

::: fastabx.Batch
    options:
      members: false

### Reserved label names { #reserved-labels }

Any column of `Dataset.labels` can be used as an ON, BY or ACROSS condition, with one restriction: it cannot be
named `index`, `score`, `size`, `is_valid`, `__cell`, `__group`, `__lookup`, `__pos` or `__triplet`, and it cannot
end with `_a`, `_b` or `_x`. Those names are used internally when building and scoring the cells. Passing such a
column to a [`Task`][fastabx.Task] raises a `ValueError`: rename it beforehand. Columns not used as conditions are
unaffected.

::: fastabx.Task
    options:
      members:
        - cells
        - from_cells

::: fastabx.Subsampler
    options:
      members: false

::: fastabx.Score
    options:
      members:
        - cells
        - collapse
        - details
        - write_csv
        - replicates
        - n_replicates

See [Alignment](#alignment) to change how sequences spanning several frames are compared.

::: fastabx.Bootstrap
    options:
      members: false

See [Bootstrap](advanced/bootstrap.md) for how to use it and what it does and does not measure.

### Statistics

See [Statistics](advanced/statistics.md) and [Bootstrap](advanced/bootstrap.md).

::: fastabx.stats.crossed_mean
    options:
      heading_level: 4

::: fastabx.stats.compare
    options:
      heading_level: 4

::: fastabx.stats.bootstrap_collapse
    options:
      heading_level: 4

::: fastabx.stats.bootstrap_details
    options:
      heading_level: 4

::: fastabx.NestedBootstrapWarning
    options:
      heading_level: 4

## Advanced

### Pooling

Pooling collapses the frame-level features of each token into a single vector, so that every token is
represented by one fixed-size embedding instead of a variable-length sequence. This is useful when you
want token-level (rather than frame-level) representations: the comparison no longer needs an
[alignment](#alignment), which makes the distance computation faster. Two methods are available:
`"mean"` averages the frames, and `"hamming"` averages them using a Hamming window (giving less
weight to the boundary frames).

::: fastabx.pool_dataset
    options:
      heading_level: 4

::: fastabx.PooledDataset
    options:
      heading_level: 4
      members: false

::: fastabx.PoolingName
    options:
      heading_level: 4

Type alias for `Literal["mean", "hamming"]`.

### Cell

::: fastabx.Cell
    options:
      heading_level: 4
      members:
        - num_triplets
        - needs_alignment

### Accessor

::: fastabx.Accessor
    options:
      heading_level: 4
      members:
        - lengths
        - batched
        - normalize_
        - __len__
        - __getitem__
        - __iter__

### Distance

::: fastabx.abx_on_cell
    options:
      heading_level: 4

::: fastabx.DistanceName
    options:
      heading_level: 4

Type alias for `Literal["euclidean", "cosine", "angular", "kl_symmetric", "identical"]`.
`"cosine"` is an alias for `"angular"`.

::: fastabx.Distance
    options:
      heading_level: 4

Type alias for `Callable[[torch.Tensor, torch.Tensor], torch.Tensor]`: a function taking two batches
of representations and returning their pairwise **frame-level** distances, as a `(n1, n2, s1, s2)`
cost lattice. Reducing that lattice to one distance per pair of sequences is the job of an
[alignment](#alignment).

Anywhere a `DistanceName` is accepted ([`Score`][fastabx.Score] and [`abx_on_cell`][fastabx.abx_on_cell]) a callable
of this shape is accepted in its place. Only the built-in `"angular"` and `"cosine"` names normalize the
dataset, so a custom distance is handed the features exactly as they are.

### Alignment { #alignment }

A [`Distance`][fastabx.Distance] compares individual frames while an `Alignment` turns the resulting
`(n1, n2, s1, s2)` cost lattice into the `(n1, n2)` distance between the sequences themselves. Dynamic time warping
is the default. When every sample has a single frame (a pooled dataset, see [Pooling](#pooling)), the alignment is
bypassed and the frame cost is used directly.

::: fastabx.AlignmentName
    options:
      heading_level: 4

Type alias for `Literal["dtw"]`, the only alignment available for now.

::: fastabx.Alignment
    options:
      heading_level: 4
      members:
        - __call__

Anywhere an `AlignmentName` is accepted, a custom callable satisfying this protocol is accepted too.
The lattice and the two length tensors are passed positionally, so an implementation may name them freely.
Extension entry-point for alignments that fastabx does not ship, such as an edit distance:

```python
def edit(cost: Tensor, sx: Tensor, sy: Tensor, *, symmetric: bool) -> Tensor:
    """Reduce a (n1, n2, s1, s2) lattice to the (n1, n2) distances between sequences."""
    ...  # your dynamic program over the lattice


Score(task, "identical", alignment=edit)
```

### Constraints on triplets

::: fastabx.Constraints
    options:
      heading_level: 4

Type alias for `Iterable[pl.Expr]`. See [With constraints](examples/constraints.md) to understand how to use them.

::: fastabx.constraints_all_different
    options:
      heading_level: 4

## Environment variables

### Behaviour

- `FASTABX_WITH_LIBRILIGHT_BUG`{ #librilight-bug }: If set to 1, changes the behaviour of
  [`Dataset.from_item`][fastabx.Dataset.from_item] to match Libri-Light. Every feature will now be one frame shorter.
  This should be set only if you want to replicate previous results obtained with Libri-Light / ZeroSpeech 2021. See
  [Slicing features](advanced/slicing.md) for more details on how features are sliced.
- `TQDM_DISABLE`: If set, every fastabx progress bar is hidden, overriding `progress` arguments and `--quiet` flags.

### Performance tuning { #perf-env }

The variables below bound the size of intermediate chunks in the scoring engine (gathers, padded batches,
distance results, triplet comparisons, constraints and reductions).
Normal usage should not require changing them: lower them if the scoring runs out of memory, raise them if you
have memory to spare and the cells are small.

- `FASTABX_MAX_SCORE_CHUNK_ROWS` (default 8192): Maximum number of rows compared at once when scoring a
  group of cells. Turn down if you have an out-of-memory error.
- `FASTABX_GATHER_CHUNK_ROWS` (default 8192): Maximum number of rows gathered and padded in a single
  batched read from the [`InMemoryAccessor`][fastabx.InMemoryAccessor].
- `FASTABX_REDUCTION_FLUSH_COLS` (default 262144): Number of accumulated columns after which the
  per-cell reduction is flushed. Larger values amortise the reduction over more cells, at the cost of
  keeping more intermediate counts around.
- `FASTABX_BOOTSTRAP_CHUNK_ELEMS` (default 16777216): Bound, in elements, on the intermediate tensors of
  the bootstrap contraction. Turn down if a bootstrap with many replicates runs out of memory.

## Exceptions

### Building a Dataset

::: fastabx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 4
      members:
        - InvalidItemFileError
        - FrequencyTypeError
        - FeaturesSizeError
        - EmptyFeaturesError
        - EmptyDataPointsError
        - EmptyDatasetError
        - NonContiguousIndicesError
        - InvalidDatasetError
        - InvalidFeaturesError
        - InvalidFeatureDtypeError
        - InvalidTimesError
        - NonFiniteError
        - TimesArrayDimensionError
        - TimesArrayFrontiersError

### Building a Task

::: fastabx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 4
      members:
        - DuplicateConditionsError
        - EmptyTaskError
        - InputTypeError
        - LabelReservedNameError
        - LabelSuffixError
        - MissingLabelError
        - UnknownConditionError
        - PrecomputedCellsError
        - InvalidCellError

### Scoring

::: fastabx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 4
      members:
        - BootstrapSubsampledTaskError
        - CollapseError
        - EmptyScoreError
        - IdenticalDistanceDimensionError
        - IncompatibleNormalizationError
        - InvalidLevelsError
        - InvalidResampleError
        - InvalidDesignError
        - InvalidUnitError
        - MismatchedScoresError
        - NaNDistanceError
        - NoBootstrapError
        - NoConstraintsError
        - SymmetricCollapseError
        - PoolingNormalizedError

### ZeroSpeech ABX

::: fastabx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 4
      members:
        - InvalidSpeakerOrContextError
        - MissingMaxXAcrossError

### Configuration

::: fastabx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 4
      members:
        - InvalidEnvironmentVariableError
