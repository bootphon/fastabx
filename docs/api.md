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
named `index`, `len`, `header`, `description`, `score`, `size`, `is_valid`, `__cell`, `__group`, `__lookup`, `__pos`
or `__triplet`, and it cannot end with `_a`, `_b` or `_x`. Those names are used internally when building and scoring
the cells. Passing such a column to a [`Task`][fastabx.Task] raises a `ValueError`: rename it beforehand. Columns not
used as conditions are unaffected.

::: fastabx.Task
    options:
      members:
        - cells
        - from_cells

::: fastabx.Subsampler
    options:
      members: false

See [Subsampling](#subsampling) to subsample the cells in another way.

::: fastabx.Score
    options:
      members:
        - cells
        - collapse
        - details
        - write_csv

See [Alignment](#alignment) to change how sequences spanning several frames are compared.

::: fastabx.BootstrapScore
    options:
      members:
        - replicates

See [Bootstrap](advanced/bootstrap.md) for how to use it and what it does and does not measure.

### Statistics

See [Statistics](advanced/statistics.md) and [Bootstrap](advanced/bootstrap.md).

::: fastabx.estimate_mean
    options:
      heading_level: 4

::: fastabx.crossed_mean
    options:
      heading_level: 4

::: fastabx.bootstrap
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

### Subsampling { #subsampling }

[Custom subsampling](advanced/extending.md#custom-subsampling) explains how to write a subsampler.

::: fastabx.BaseSubsampler
    options:
      heading_level: 4
      members:
        - __call__
        - description
        - __add__

::: fastabx.SizeSubsampler
    options:
      heading_level: 4
      members: false

::: fastabx.AcrossGroupSubsampler
    options:
      heading_level: 4
      members: false

::: fastabx.CellIndices
    options:
      heading_level: 4
      members: false

### Accessor

::: fastabx.Accessor
    options:
      heading_level: 4
      members:
        - device
        - lengths
        - batched
        - __len__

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
of this shape is accepted in its place. It is handed the features exactly as they are: the built-in `"angular"`
distance normalizes the frames by itself.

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

The variables below bound the size of intermediate chunks in the scoring engine: gathers, padded batches, frame
lattices and reductions. See [Performance and memory](advanced/performance.md#performance) for what they do and do
not bound. They do not bound the resident dataset or extra allocations inside custom callables.
Normal usage should not require changing them: lower them if the scoring runs out of memory, raise them if you
have memory to spare and the cells are small.

- `FASTABX_MAX_LATTICE_ELEMENTS` (default 67108864, i.e. 2<sup>26</sup>): Maximum number of elements of
  the frame-level distance lattice built at once, `X rows × target rows × X frames × target frames`. Both the
  X and the target side are split to stay under it. Turn down first if you have an out-of-memory error.
- `FASTABX_MAX_SCORE_CHUNK_ROWS` (default 8192): Maximum number of target rows compared at once when
  scoring a group of cells, or of pairs when scoring many small groups at a time, whatever the lattice budget.
- `FASTABX_GATHER_CHUNK_ROWS` (default 8192): Maximum number of rows gathered and padded in a single
  batched read from the accessor. Several small groups share one read, and a group larger than this is read in
  several times. [`pool_dataset`][fastabx.pool_dataset] reads at
  most this many items at a time too.
- `FASTABX_REDUCTION_FLUSH_COLS` (default 262144): Number of accumulated columns after which the
  per-cell reduction is flushed. Larger values amortise the reduction over more cells, at the cost of
  keeping more intermediate counts around.
- `FASTABX_BOOTSTRAP_CHUNK_ELEMS` (default 16777216): Maximum number of elements of the intermediate results when
  counting or collapsing the bootstrap replicates. Turn down if a bootstrap runs out of memory.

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
        - InvalidSubsamplingError
        - InvalidCellError

### Scoring

::: fastabx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 4
      members:
        - BootstrapGroupsError
        - CollapseError
        - EmptyScoreError
        - IdenticalDistanceDimensionError
        - InvalidLevelsError
        - InvalidResampleError
        - InvalidDesignError
        - InvalidUnitError
        - MismatchedScoresError
        - SymmetricCollapseError
        - NaNDistanceError
        - InvalidConstraintsError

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
