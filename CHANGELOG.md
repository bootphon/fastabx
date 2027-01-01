# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and fastabx adheres to
[semantic versioning](https://semver.org/spec/v2.0.0.html).

Releases up to and including 0.8.0 predate this file and are documented at
<https://github.com/bootphon/fastabx/releases>.

## Unreleased

### Added

- Bootstrap: `BootstrapScore` is a `Score` that also resamples the tokens of every cell, reusing the distance
  computations of the point estimate. `fastabx.bootstrap` averages the replicates, down to one score per
  group or to a single score, and can also resample categories (speakers, contexts, phones) without rescoring.
- `fastabx.estimate_mean` gives the mean error rate of a group of models, or its difference with a baseline group,
  with the unbiased estimator of its variance over speakers and models, as in Schatz et al. (2021, PNAS). The models
  of the two groups can be independent or paired. `fastabx.crossed_mean` does the same for any table with a
  fully crossed design.
- `Score.details(symmetric=True)` merges the (a, b) and (b, a) cells of each contrast before collapsing.
- `Score` records the `on`, `by` and `across` conditions of its task.
- `FASTABX_BOOTSTRAP_CHUNK_ELEMS` bounds the intermediate results of the bootstrap.
- `FASTABX_MAX_LATTICE_ELEMENTS` bounds the frame-level distance lattice built at once, splitting both the X and the
  target side of a group.
- `scripts/benchmark.py` measures the runtime, peak memory and score of synthetic scoring and loading workloads.

### Changed

- On GPU, small groups of cells are scored many at a time instead of one by one, for the built-in distances without
  constraints. On the triphones of LibriSpeech dev-clean with the ZeroSpeech subsampling, on an H100, scoring goes
  from 70 s to 2.6 s across speakers, and from 6.7 s to 0.4 s within speaker. A score may change slightly
  in the rare cells where two distances are equal up to rounding.
- Groups of cells that compare many of the same sequences share one matrix of distances, computed by blocks of
  sequences of similar lengths. On the phonemes of DiscoPhon English dev, ignoring the context, scoring goes from 5.4 s
  to 1.7 s within speaker and from 27 s to 8.5 s across speakers on an A40, and is about 7 to 8 times faster on CPU. A
  custom distance is also about 3 times faster on GPU, across speakers on the triphones of the same dataset. As above, a
  score may change slightly on GPU in the cells where two distances are equal up to rounding.
- `len`, `header` and `description` are now reserved label names: using one as an ON, BY or ACROSS condition raises
  `LabelReservedNameError`. Before, `len` could fail with an unrelated error, and the other two were missing from the
  results.
- Sequences that all have the same length are read without computing a padding mask.
- The angular distance normalizes the frames it compares, instead of the whole dataset in place. Scoring no longer
  modifies the dataset: it can be scored with several distances in any order, and pooled afterwards. `abx_on_cell` is
  now correct on features that are not normalized.
- `Dataset.from_item`, `Dataset.from_item_with_times` and `Dataset.from_item_and_units` store the frames shared by
  overlapping items once. On the triphones of LibriSpeech dev-clean, the peak GPU memory of the ZeroSpeech ABX goes
  from 11.9 GB to 2.8 GB.
  `accessor.data` is no longer the concatenation of the items: use `accessor[i]` or `accessor.batched` to read them.
- `Task` subsamples the cells before attaching their datapoints: 6x faster on the same task, with identical cells.
- Grouped scoring trims excess chunk padding before computing each group's frame distances.
- Win/tie counting sorts each row of X-to-A distances and locates every B by binary search, instead of building
  every triplet: memory is proportional to the number of pairs of a group, not of its triplets. On a large
  unsubsampled pooled task, peak memory drops from 17.7 GB to 0.4 GB and runtime by 20x. Scores are unchanged.
- Constraints are evaluated once per distinct combination of the labels they use, and counted in chunks of
  triplets, instead of materialising a mask of every triplet of the task: 16x faster and 20x less memory on a
  large constrained task. Constraints must be row-wise expressions; aggregations over triplets are not supported.
- A group larger than `FASTABX_GATHER_CHUNK_ROWS` is gathered chunk by chunk as it is compared. Gathers are
  also limited to 32768 frames: large groups use less memory, PyTorch caches much less of it, and they are scored
  faster because their sequences are padded less.
- `Dataset.from_item` allocates the output once, and checks, moves and slices the features by blocks of 32 MB
  instead of file by file. It holds at most one block and one feature file besides the output. Feature files
  with different dtypes now raise `InvalidFeaturesError` unless `dtype=` is given. The same goes for
  `Dataset.from_item_with_times`, which first reads the times of all the files.
- Missing files are reported before any feature is loaded.
- `Dataset.from_item_with_times` locates each item by binary search in the timestamps, which must now be sorted in
  non-decreasing order (`InvalidTimesError` otherwise).
- `Dataset.from_numpy` converts the array to a tensor directly instead of through a polars DataFrame, and so accepts
  label columns of any name. The features are stored row-major.
- `pool_dataset` pools the items by batches of equal length (hamming pooling may differ by a few ulps from pooling
  each item), and raises `InvalidFeatureDtypeError` on integer features instead of a torch `RuntimeError`.
- `Subsampler` raises `ValueError` for a size below 2 (previously `TypeError`), `InputTypeError` for a non-integer
  size, and accepts NumPy integers.
- `abx_on_cell` accepts the name of a built-in alignment (`alignment="dtw"`, the default), like `Score`.
- The `Dataset.from_*` constructors return an instance of the class they are called on. `PooledDataset` is only
  built by `pool_dataset`: its inherited constructors raise `TypeError` instead of returning a plain `Dataset`.
- Unknown distance and pooling names raise a `ValueError` that lists the valid names.
- `Dataset.from_dataframe` reads every label column of a CSV file as a string, like the item files, so distinct
  labels such as speakers `01` and `1` are no longer merged. It raises `TypeError` for an unsupported `source`.
- `Task` raises `InputTypeError` when `by` or `across` is a single string instead of a list.
- The default `feature_maker` and `time_maker` load each file with `torch.load(path, map_location="cpu")`, so
  features saved from a GPU load on a CPU-only machine. They are now `None` in the signatures.
- The `distance_name` argument and attribute of `Score`, and the `distance_name` argument of `abx_on_cell`, are renamed
  to `distance`: they also accept a callable.
- `NoConstraintsError` is renamed to `InvalidConstraintsError`: it is also raised for unknown or badly suffixed columns.
- `Accessor.lengths` is given any array-like of indices, like `Accessor.batched`, instead of a list only.
- `Dataset`, `Batch` and `Cell` are compared by identity: `==` used to raise an error on their tensors or labels.
- `zerospeech_abx` rejects an unknown distance before loading the features.
- `Subsampler` chains two new subsamplers, `AcrossGroupSubsampler` and `SizeSubsampler`, and `Task` accepts any
  `BaseSubsampler`. They are called on a `CellIndices`, the cells before their datapoints are attached, and no longer on
  a DataFrame of complete cells. `Subsampler.__call__` and `Subsampler.description` no longer take `with_across`.
  `Subsampler(max_size_group, max_x_across, seed)` still gives the same cells, but no longer has these three as
  attributes.
- `Task.from_cells` only requires the `index_a`, `index_b` and `index_x` columns: `header` and `description` are optional.
- `Task.cells` no longer has the `header` and `description` columns, which took most of its memory: they are built when
  a `Cell` is read. Cells taken from `Task.cells` and given to `Task.from_cells` get the default ones, unless these
  columns are added.

### Removed

- `__getitem__` and `__iter__` in the `Accessor` protocol, which fastabx never used. `InMemoryAccessor` still has them.
- `Dataset.normalize_`, and `normalize_` and `is_normalized` in the `Accessor` protocol: an accessor only has to return
  its features.
- `IncompatibleNormalizationError` and `PoolingNormalizedError`, which can no longer happen.

### Fixed

- `abx_on_cell` on CUDA could differ from `Score` in the last bit, because of an inexact division.
- An item file whose onsets (or offsets) are all zero no longer crashes while its times are parsed as decimals.
- Times written in scientific notation (`5e-05`) are rejected with an `InvalidItemFileError`: the decimal
  parser silently read them as 0.
- An exception raised inside a user's `feature_maker` or `time_maker`, including a `KeyError`, now propagates
  as is instead of being reported as missing feature files.
- `extension` must contain a dot: `"pt"` used to also match files such as `script`. Directories whose name ends
  with the extension are no longer taken for feature files.
- `Dataset.from_item_and_units` also strips Windows-style directories from the audio paths, and its duplicate
  identifiers error lists the duplicates. Its matching on base names is documented.

## 0.10.0

### Added

- CI and releases install the wheel and source distribution in clean environments and smoke-test them.
- Documentation on hierarchical versus triplet-weighted averaging, count precision, timestamp validation
  and subsampling reproducibility.
- `Dataset.from_*` constructors accept a `dtype` argument; `dtype=None` preserves the input precision.
- Datasets, timestamps and item files are validated: row counts, feature shapes, slice boundaries, item
  intervals, frequencies and non-finite features.

### Changed

- Angular/cosine distance: two zero frames are at distance 0, and a zero frame is at distance 0.5 from any
  nonzero frame. Scores involving zero frames can change.
- The CLI accepts fractional feature frequencies (`--frequency 49.95`), written as decimal strings in the
  JSON output.
- Tabular constructors preserve floating input precision instead of casting to float32. Pass
  `dtype=torch.float32` for the previous behavior.
- Item-file labels are always read as strings, so numeric speaker IDs now have the `String` dtype.
- Cell sizes are Int64, and win/tie counts no longer lose precision beyond float32.
- `Score.cells` stores the cell scores as Float64 instead of Float32, and `abx_on_cell` returns a float64
  tensor.

### Fixed

- NaN distances raise `NaNDistanceError` instead of counting as ties.
- Null ON, BY or ACROSS labels raise `MissingLabelError` instead of silently dropping rows.
- Labels such as speakers `01` and `1` are no longer merged.
- Constraints strip exactly one `_a`/`_b`/`_x` suffix, so labels like `mic_b` work; a column without a
  suffix or with an unknown label raises `NoConstraintsError`.
- Subsampling no longer merges distinct cells whose labels contain hyphens, and ACROSS subsampling samples
  complete X condition combinations.
- Pooling keeps features aligned with labels after timestamp-based loading.
- Chunked scoring preserves custom distance/alignment output dtypes, so the chunk size cannot change scores.
- L2 normalization no longer overflows or underflows on extreme magnitudes.
- Hamming pooling and score reduction support float64; callable distances need not be hashable.
- Duplicate audio identifiers in units files are rejected instead of silently overwritten.
- Cell order is deterministic when Polars runs multithreaded, so subsampling with a fixed seed is reproducible.

## 0.9.0

### Added

- `Accessor` is now a public protocol, and `Dataset.accessor` accepts any implementation of it.
- `Alignment` is a protocol too, and `Score` takes an `alignment` argument: either the name of a built-in
  one (only `"dtw"` for now) or a custom callable.
- `Score` and `abx_on_cell` accept a custom `Distance` callable.
- Every exception the public API raises is importable from the top-level `fastabx` namespace.
- `device` and `progress` arguments on the `Dataset` constructors, and `progress` on `Score` and
  `zerospeech_abx`.
- CLI: `--device`, `--output {text,json}`, `--write-csv PATH` and `--quiet`/`-q`.
- `Task` supports negative indices, so `task[-1]` is the last cell rather than an `IndexError`.

### Changed

- `Score.collapse` raises the new `EmptyScoreError` when every cell has a null score.
- `Cell.use_dtw` is now `Cell.needs_alignment`.
- `CollapseError` now lists the condition columns that are still present when `collapse` cannot pick an
  order on its own.
- A `Task` for which no cell can be built raises `EmptyTaskError`.
- The CLI rejects a `--max-size-group` or `--max-x-across` below 2, and a non-positive `--frequency`.

### Removed

- `FASTABX_OUTPUT` is gone; the CLI output format is now chosen with `--output {text,json}`.

### Fixed

- `pool_dataset` refuses a `Dataset` that a previous `"angular"` or `"cosine"` `Score` had L2-normalized in
  place.
- A condition column whose name starts with `index` (`indexer`, `index_of_speaker`, ...) is no
  longer mistaken for one of the internal `index_a` / `index_b` / `index_x` columns.
- `Task.from_cells` rejects a symmetric cell with fewer than two rows in `index_a`.
- An empty dataset raises `EmptyDatasetError`.
- `hamming_pooling` uses the symmetric window (`periodic=False`) instead of the periodic one.
- `apply_constraints` pins the order of each cell's `is_valid` mask.
