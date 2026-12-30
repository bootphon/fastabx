"""Data utilities."""

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import partial
from pathlib import Path
from typing import Any, Self

import numpy as np
import polars as pl
import polars.selectors as cs
import torch
from tqdm import tqdm

from fastabx.accessor import Accessor, ArrayLike, InMemoryAccessor
from fastabx.utils import hide_progress, resolve_device, with_librilight_bug
from fastabx.verify import EmptyDatasetError, InvalidDatasetError, InvalidFeaturesError, verify_feature_shape

__all__ = [
    "Dataset",
    "EmptyFeaturesError",
    "FeaturesSizeError",
    "FrequencyTypeError",
    "InvalidItemFileError",
    "InvalidTimesError",
    "NonFiniteError",
    "TimesArrayDimensionError",
    "TimesArrayFrontiersError",
]


def _is_pandas_dataframe(obj: object) -> bool:
    """Check if ``obj`` is a pandas DataFrame without importing pandas."""
    cls = type(obj)
    return cls.__name__ == "DataFrame" and cls.__module__.split(".", 1)[0] == "pandas"


def find_all_files(root: str | Path, extension: str) -> dict[str, Path]:
    """Recursively find all files whose name ends with ``extension`` in ``root``.

    Each one is keyed by its path relative to ``root``, in POSIX form, without ``extension``. The extension is a
    filename suffix, so it must contain a dot: ``".pt"``, or ``"_features.pt"``, but not ``"pt"``, which would also
    match ``script``.
    """
    if "." not in extension:
        msg = f"`extension` must contain a dot, such as '.{extension}', not {extension!r}: it is a filename suffix."
        raise ValueError(msg)
    r = Path(root)
    files = (p for p in r.rglob(f"*{extension}") if p.is_file())
    return dict(sorted((p.relative_to(r).as_posix().removesuffix(extension), p) for p in files))


class InvalidItemFileError(Exception):
    """The item file is invalid."""


def parse_times(column: pl.Series) -> pl.Series:
    """Parse a column of onsets or offsets, written as strings, into decimals.

    The precision and scale are inferred from the values, except when none of them has a nonzero digit: polars
    cannot infer a decimal type from zeros alone, and every such value is exactly representable with scale 0.
    Scientific notation is rejected, since the decimal parser would silently read ``1e-3`` as 0.
    """
    scientific = column.str.contains(r"^[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+$")
    if scientific.any():
        example = column.filter(scientific)[0]
        msg = (
            f"Column {column.name!r} holds times in scientific notation, such as {example!r}. "
            f"Write the times as plain decimal numbers instead, e.g. '0.00005' rather than '5e-05'."
        )
        raise InvalidItemFileError(msg)
    if not column.str.contains("[1-9]").any():
        return column.str.to_decimal(scale=0)
    return column.str.to_decimal(inference_length=len(column))


def read_labels(item: str | Path, file_col: str, onset_col: str, offset_col: str) -> pl.DataFrame:
    """Return the labels from the path to the item file."""
    match ext := Path(item).suffix:
        case ".item":
            df = pl.read_csv(item, separator=" ", infer_schema=False)
        case ".csv":
            df = pl.read_csv(item, infer_schema=False)
        case ".jsonl" | ".ndjson":
            schema_overrides = {file_col: pl.String, onset_col: pl.String, offset_col: pl.String}
            df = pl.read_ndjson(item, schema_overrides=schema_overrides)
        case _:
            msg = f"File extension {ext} is not supported. Supported extensions are .item, .csv, .jsonl, .ndjson."
            raise InvalidItemFileError(msg)
    if df.is_empty():
        raise EmptyDatasetError
    if missing := {file_col, onset_col, offset_col} - set(df.columns):
        msg = f"Item metadata is missing required columns: {sorted(missing)}"
        raise InvalidItemFileError(msg)
    return df.with_columns(parse_times(df[onset_col]), parse_times(df[offset_col]))


def read_csv_labels_as_strings(
    source: str | Path, separator: str, feature_columns: str | Collection[str]
) -> pl.DataFrame:
    """Read a CSV file of labels and features, with every label column read as a string.

    Only the feature columns have their types inferred: as in :py:func:`read_labels`, inferring the types of the
    labels would merge distinct labels such as speakers ``01`` and ``1``.
    """
    features = {feature_columns} if isinstance(feature_columns, str) else set(feature_columns)
    columns = pl.scan_csv(source, separator=separator).collect_schema().names()
    labels = {name: pl.String for name in columns if name not in features}
    return pl.read_csv(source, separator=separator, schema_overrides=labels)


class FrequencyTypeError(TypeError):
    """If frequency is of a type that can lead to floating-point unexpected behavior."""

    def __init__(self) -> None:
        super().__init__(
            "`frequency` is getting converted to Decimal. To avoid floating point errors, it should be "
            "an int, str, or Decimal. In particular, we don't allow `frequency` to be a float but not an int."
        )


def decimal_frequency(frequency: int | str | Decimal) -> Decimal:
    """Convert frequency to a Decimal."""
    if isinstance(frequency, (int, str, Decimal)) and not isinstance(frequency, bool):
        try:
            value = Decimal(str(frequency))
        except InvalidOperation:
            msg = "frequency must be a positive finite decimal"
            raise ValueError(msg) from None
        if not value.is_finite() or value <= 0:
            msg = "frequency must be positive and finite"
            raise ValueError(msg)
        return value
    raise FrequencyTypeError


def item_frontiers(
    frequency: int | str | Decimal,
    onset_col: str,
    offset_col: str,
) -> tuple[pl.Expr, pl.Expr, pl.Expr, pl.Expr]:
    """Frontiers [start, end[ in the input features and in the concatenated ones."""
    frequency = decimal_frequency(frequency)
    start = (pl.col(onset_col) * frequency - Decimal("0.5")).ceil().cast(pl.Int64).alias("start")
    end = (pl.col(offset_col) * frequency - Decimal("0.5")).floor().cast(pl.Int64).alias("end")
    if not with_librilight_bug():
        end += 1
    length = (end - start).alias("length")
    right = length.cum_sum().alias("right")
    left = length.cum_sum().shift(1).fill_null(0).alias("left")
    return start, end, left, right


class FeaturesSizeError(ValueError):
    """To raise if the features size is not correct."""

    def __init__(self, fileid: str, start: int, end: int, actual: int) -> None:
        super().__init__(
            f"Input features length is not correct for file {fileid}. It has a length {actual}, "
            f"but we are slicing between [{start}, {end}[.\n"
            f"The most common reason for this is that there is one frame missing in the features, because "
            f"of how the convolutional layers are defined in your model and because the phoneme under consideration "
            f"is at the very end of the file. You can either add padding to the convolutions, or add a bit of silence "
            f"at the end of the audio file."
        )


class EmptyFeaturesError(ValueError):
    """Raised when empty features are found when building the dataset."""

    def __init__(self, df: pl.DataFrame) -> None:
        super().__init__(
            f"{len(df)} empty entries found. These entries are shorter than a single unit at the given frequency. "
            f"First, check that the given frequency is correct. Then, if you intend to compute ABX on units this large"
            f", you must first remove these entries from your item file. "
            f"Refer to https://docs.cognitive-ml.fr/fastabx/advanced/slicing.html for details on how features are "
            f"sliced. The empty entries are: \n{df}"
        )


def missing_files_error(found: set[str], to_find: set[str]) -> FileNotFoundError:
    """Error to raise when some files are missing."""
    return FileNotFoundError(
        f"{len(to_find - found)} files missing to build the Dataset. "
        f"Only {len(found & to_find)} out of {len(to_find)} have been found. "
        "Make sure to use the correct directory and file extension."
    )


class NonFiniteError(ValueError):
    """To raise if non-finite features have been found."""

    def __init__(self, fileid: str | None = None) -> None:
        source = "tabular input" if fileid is None else f"file '{fileid}'"
        super().__init__(f"Non-finite values detected in features for {source}")


def verify_intervals(labels: pl.DataFrame, onset_col: str, offset_col: str) -> None:
    """Reject empty metadata and invalid intervals; both boundaries are inclusive."""
    if labels.is_empty():
        raise EmptyDatasetError
    onset, offset = pl.col(onset_col), pl.col(offset_col)
    invalid = (
        onset.is_null()
        | offset.is_null()
        | ~onset.cast(pl.Float64).is_finite()
        | ~offset.cast(pl.Float64).is_finite()
        | (onset < 0)
        | (offset < onset)
    )
    if labels.select(invalid.any()).item():
        msg = "Item intervals must have finite non-null times with 0 <= onset <= offset."
        raise InvalidItemFileError(msg)


def prepare_features(
    features: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype | None,
    fileid: str | None = None,
    dimension: int | None = None,
) -> torch.Tensor:
    """Validate features before and after an explicit dtype conversion."""
    verify_feature_shape(features, dimension)
    if not torch.isfinite(features).all():
        raise NonFiniteError(fileid)
    converted = features.detach().to(device=device, dtype=dtype)
    if converted.dtype != features.dtype and not torch.isfinite(converted).all():
        raise NonFiniteError(fileid)
    return converted


class InvalidTimesError(ValueError):
    """Timestamps must be finite, sorted, and match the feature frame count."""


# Size of the blocks of features that are checked, moved to the device and sliced at once when loading a dataset.
LOADING_BLOCK_BYTES = 2**25


@dataclass(frozen=True)
class SharedFrames:
    """Which frames of the files are kept in memory, and where the items are among them.

    Items often overlap: each phone belongs to up to three triphones. A frame is stored once, whatever the number of
    items it belongs to. The frames of a file covered by its items form disjoint ``[start, end[`` runs, and the runs
    of all the files are stored one after the other.

    :param starts: The start of each run in its file.
    :param ends: The end of each run in its file.
    :param per_file: The number of runs of each file.
    :param item_starts: The start of each item in the stored frames.
    """

    starts: np.ndarray
    ends: np.ndarray
    per_file: np.ndarray
    item_starts: np.ndarray

    @classmethod
    def from_items(cls, files: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> Self:
        """Merge the overlapping or adjacent items of each file.

        :param files: The number of the file of each item, from 0, in increasing order.
        :param starts: The start of each item in its file, non-negative.
        :param ends: The end of each item in its file.
        """
        order = np.lexsort((starts, files))
        shift = files[order] * (int(ends.max()) + 1)  # Put the files one after the other, without any contact.
        sorted_starts, sorted_ends = starts[order] + shift, ends[order] + shift
        reached = np.maximum.accumulate(sorted_ends)
        is_first = np.ones(len(order), dtype=bool)
        is_first[1:] = sorted_starts[1:] > reached[:-1]
        firsts = np.flatnonzero(is_first)
        run_starts = sorted_starts[firsts]
        run_ends = reached[np.append(firsts[1:], len(order)) - 1]
        lengths = run_ends - run_starts
        run_of_item = is_first.cumsum() - 1
        item_starts = np.empty_like(starts)
        item_starts[order] = (lengths.cumsum() - lengths - run_starts)[run_of_item] + sorted_starts
        return cls(
            starts=run_starts - shift[firsts],
            ends=run_ends - shift[firsts],
            per_file=np.bincount(files[order][firsts]),
            item_starts=item_starts,
        )


class FrameWriter:
    """Fill the features of a dataset with some frames of each file, file after file, through a block of features.

    Files are first copied one after the other in a block, of at least ``LOADING_BLOCK_BYTES``. Once it is full, it
    is checked, moved to the device, and all its frames to keep are gathered at once. This is much cheaper than doing
    it for every file. The output is allocated when the first file gives the feature dimension and dtype. If it is of
    floating-point dtype, it has one more column, for :py:meth:`.InMemoryAccessor.normalize_`.

    :param total: The total number of frames to keep.
    :param device: The device of the output.
    :param dtype: The dtype of the output, or ``None`` to keep the one of the features.
    """

    def __init__(self, total: int, device: torch.device, dtype: torch.dtype | None) -> None:
        self.total = total
        self.device = device
        self.dtype = dtype
        self.data: torch.Tensor | None = None  # The features, without the additional column
        self._storage: torch.Tensor | None = None
        self._written = 0  # Number of frames of ``data`` already written
        self._block: torch.Tensor | None = None
        self._used = 0  # Number of frames of the block already used
        self._files: list[tuple[str, int, int]] = []  # Identifier and [start, end[ frontiers in the block
        self._starts: list[np.ndarray] = []  # Frontiers in the block of the runs of frames to keep, one array per file
        self._ends: list[np.ndarray] = []

    def add(self, fileid: str, features: torch.Tensor, starts: np.ndarray, ends: np.ndarray) -> None:
        """Add the ``[start, end[`` runs of frames of a file, after the ones of the previous files in the output."""
        features = features.detach()
        verify_feature_shape(features, None if self.data is None else self.data.size(1))
        size = features.size(0)
        if self.data is None:
            dtype = self.dtype or features.dtype
            columns = features.size(1) + int(dtype.is_floating_point)
            self._storage = torch.empty((self.total, columns), dtype=dtype, device=self.device)
            self.data = self._storage[:, : features.size(1)]
        elif self.dtype is None and features.dtype != self.data.dtype:
            msg = (
                f"The features of file {fileid!r} have dtype {features.dtype}, but the previous files have "
                f"{self.data.dtype}. Pass `dtype=` to convert every file to the same dtype."
            )
            raise InvalidFeaturesError(msg)
        block = self._reserve(features)
        block[self._used : self._used + size] = features
        self._files.append((fileid, self._used, self._used + size))
        self._starts.append(starts + self._used)
        self._ends.append(ends + self._used)
        self._used += size

    def _reserve(self, features: torch.Tensor) -> torch.Tensor:
        """Return a block with enough room left for the given features, flushing the current one if needed."""
        block, size = self._block, features.size(0)
        if block is not None and (block.dtype, block.device) == (features.dtype, features.device):
            if self._used + size <= block.size(0):
                return block
            self.flush()
            if size <= block.size(0):
                return block
        self.flush()
        frames = max(size, LOADING_BLOCK_BYTES // (features.size(1) * features.element_size()))
        self._block = features.new_empty((frames, features.size(1)))
        return self._block

    def flush(self) -> None:
        """Write the frames to keep of the block to the output, and empty the block."""
        if self._block is None or self.data is None or not self._files:
            return
        block = self._block[: self._used].to(self.device)
        self._verify_finite(block)
        if block.dtype != self.data.dtype:
            block = block.to(self.data.dtype)
            self._verify_finite(block)
        starts, lengths = np.concatenate(self._starts), np.concatenate(self._ends) - np.concatenate(self._starts)
        count = int(lengths.sum())
        frames = np.repeat(starts - (lengths.cumsum() - lengths), lengths) + np.arange(count)
        kept = block.index_select(0, torch.from_numpy(frames).to(self.device))
        self.data[self._written : self._written + count] = kept
        self._written += count
        self._files, self._starts, self._ends, self._used = [], [], [], 0

    def accessor(self, indices: dict[int, tuple[int, int]]) -> InMemoryAccessor:
        """Finish writing, and return an accessor to the items at the given frontiers in the output."""
        self.flush()
        if self.data is None or self._storage is None:
            raise EmptyDatasetError
        if self._storage.size(1) == self.data.size(1):
            return InMemoryAccessor(indices, self.data, self.device)
        return InMemoryAccessor._from_storage(indices, self._storage, self.device)  # ruff: ignore[private-member-access]

    def _verify_finite(self, block: torch.Tensor) -> None:
        """Raise an error that names the first file of the block with non-finite features, if there is one."""
        if torch.isfinite(block).all():
            return
        for fileid, start, end in self._files:
            if not torch.isfinite(block[start:end]).all():
                raise NonFiniteError(fileid)


def load_data_from_item[T](
    mapping: Mapping[str, T],
    labels: pl.DataFrame,
    frequency: int | str | Decimal,
    feature_maker: Callable[[T], torch.Tensor],
    file_col: str,
    onset_col: str,
    offset_col: str,
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
    progress: bool = True,
) -> InMemoryAccessor:
    """Load all data in memory on ``device``.

    Only the frames that belong to an item are kept, once each (see :py:class:`SharedFrames`). The output tensor is
    allocated once, and filled by a :py:class:`FrameWriter`: besides it, only one file and one block of files are held.
    """
    verify_intervals(labels, onset_col, offset_col)
    metadata = labels[[file_col, onset_col, offset_col]].with_row_index()
    frontiers = item_frontiers(frequency, onset_col, offset_col)
    lazy = metadata.lazy().sort(file_col, maintain_order=True).with_columns(*frontiers)
    empty = lazy.filter(pl.col("end") <= pl.col("start")).sort("index").select(file_col, onset_col, offset_col)
    items = lazy.select("index", "start", "end", file=pl.col(file_col).rle_id())
    by_file_lazy = lazy.select(file_col, "start", "end").group_by(file_col, maintain_order=True).agg("start", "end")
    empty, items, by_file = pl.collect_all([empty, items, by_file_lazy])
    if not empty.is_empty():
        raise EmptyFeaturesError(empty)

    index, item_starts, item_ends, files = (
        items[name].to_numpy().astype(np.int64) for name in ("index", "start", "end", "file")
    )
    frames = SharedFrames.from_items(files, item_starts, item_ends)
    last_runs = frames.per_file.cumsum().tolist()
    writer = FrameWriter(int((frames.ends - frames.starts).sum()), device, dtype)
    progress_bar = tqdm(
        by_file.iter_rows(),
        desc="Building dataset",
        total=len(by_file),
        disable=hide_progress(progress=progress),
    )
    for (fileid, starts, ends), first_run, last_run in zip(progress_bar, [0, *last_runs[:-1]], last_runs, strict=True):
        try:
            source = mapping[fileid]
        except KeyError as error:
            raise missing_files_error(set(mapping), set(by_file[file_col].unique())) from error
        features = feature_maker(source)
        verify_feature_shape(features)
        for start, end in zip(starts, ends, strict=True):
            if end > features.size(0):
                raise FeaturesSizeError(fileid, start, end, features.size(0))
        writer.add(fileid, features, frames.starts[first_run:last_run], frames.ends[first_run:last_run])
    lefts = np.empty_like(item_starts)
    lengths = np.empty_like(item_starts)
    lefts[index], lengths[index] = frames.item_starts, item_ends - item_starts
    return writer.accessor(dict(enumerate(zip(lefts.tolist(), (lefts + lengths).tolist(), strict=True))))


class TimesArrayDimensionError(ValueError):
    """To raise if the times array is not 1D."""

    def __init__(self) -> None:
        super().__init__("Only 1D times array are supported")


class TimesArrayFrontiersError(ValueError):
    """To raise if we select nothing."""

    def __init__(self, fileid: str, onset: float, offset: float) -> None:
        super().__init__(f"No times were found between onset={onset}, offset={offset} for file {fileid}")


def frames_between(times: torch.Tensor, onsets: list[Decimal], offsets: list[Decimal]) -> tuple[list[int], list[int]]:
    """Return the ``[start, end[`` frames of each item, whose times satisfy ``onset <= time <= offset``.

    Those frames are contiguous since ``times`` is sorted, so each item is located by binary search.
    """
    bounds = torch.tensor(
        [[float(t) for t in onsets], [float(t) for t in offsets]], dtype=times.dtype, device=times.device
    )
    starts = torch.searchsorted(times, bounds[0], side="left")
    ends = torch.searchsorted(times, bounds[1], side="right")
    return starts.tolist(), ends.tolist()


def load_data_from_item_with_times[T](
    paths_features: Mapping[str, T],
    paths_times: Mapping[str, T],
    labels: pl.DataFrame,
    feature_maker: Callable[[T], torch.Tensor],
    time_maker: Callable[[T], torch.Tensor],
    file_col: str,
    onset_col: str,
    offset_col: str,
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
    progress: bool = True,
) -> tuple[dict[int, tuple[int, int]], torch.Tensor]:
    """Load all data in memory on ``device``, using features and times array."""
    verify_intervals(labels, onset_col, offset_col)
    metadata = labels[[file_col, onset_col, offset_col]].with_row_index()
    by_file = (
        metadata.sort(file_col, maintain_order=True)
        .group_by(file_col, maintain_order=True)
        .agg("index", onset_col, offset_col)
    )
    data, all_indices, right = [], {}, 0
    scales = [
        column_dtype.scale
        for column_dtype in (labels.schema[onset_col], labels.schema[offset_col])
        if isinstance(column_dtype, pl.Decimal)
    ]
    decimals = max(scales) if len(scales) == 2 else None
    for fileid, indices, onsets, offsets in tqdm(
        by_file.iter_rows(),
        desc="Building dataset",
        total=len(by_file),
        disable=hide_progress(progress=progress),
    ):
        try:
            sources = paths_features[fileid], paths_times[fileid]
        except KeyError as error:
            raise missing_files_error(
                set(paths_features) & set(paths_times), set(by_file[file_col].unique())
            ) from error
        dimension = data[0].size(1) if data else None
        features = prepare_features(feature_maker(sources[0]), device, dtype, fileid, dimension)
        times = time_maker(sources[1]).detach().to(device=device, dtype=torch.float64)
        if times.ndim != 1:
            raise TimesArrayDimensionError
        if times.numel() != features.size(0) or not torch.isfinite(times).all():
            msg = f"Timestamps for {fileid!r} must be finite and have one entry per feature frame."
            raise InvalidTimesError(msg)
        if (times[1:] < times[:-1]).any():
            msg = f"Timestamps for {fileid!r} must be sorted in non-decreasing order."
            raise InvalidTimesError(msg)
        if decimals is not None:
            times = times.round(decimals=decimals)
        starts, ends = frames_between(times, onsets, offsets)
        pieces = []
        for index, onset, offset, start, end in zip(indices, onsets, offsets, starts, ends, strict=True):
            if end <= start:
                raise TimesArrayFrontiersError(fileid, float(onset), float(offset))
            pieces.append(features[start:end])
            all_indices[index] = (right, right + end - start)
            right += end - start
        data.append(torch.cat(pieces))  # One copy per file, so that the whole file is not kept alive.
    return all_indices, torch.cat(data, dim=0)


@dataclass
class Dataset:
    """Simple interface to a dataset.

    :param labels: ``pl.DataFrame`` containing the labels of the datapoints.
    :param accessor: :py:class:`.Accessor` to the data, usually an :py:class:`.InMemoryAccessor`.
    """

    labels: pl.DataFrame
    accessor: Accessor

    def __post_init__(self) -> None:
        if len(self.labels) != len(self.accessor):
            msg = f"Labels and accessor must have the same length, got {len(self.labels)} and {len(self.accessor)}."
            raise InvalidDatasetError(msg)

    def __repr__(self) -> str:
        return f"labels:\n{self.labels!r}\naccessor: {self.accessor!r}"

    def normalize_(self) -> Self:
        """L2 normalization of the data. Idempotent: a second call is a no-op."""
        self.accessor.normalize_()
        return self

    @classmethod
    def from_item(
        cls,
        item: str | Path,
        root: str | Path,
        frequency: int | str | Decimal,
        *,
        feature_maker: Callable[[str | Path], torch.Tensor] | None = None,
        extension: str = ".pt",
        file_col: str = "#file",
        onset_col: str = "onset",
        offset_col: str = "offset",
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        progress: bool = True,
    ) -> Self:
        """Create a dataset from an item file.

        See :doc:`/items` for the format of the item file, and how ``#file`` is matched to the feature files.

        If you want to keep the Libri-Light bug to reproduce previous results,
        set the environment variable FASTABX_WITH_LIBRILIGHT_BUG=1.

        :param item: Path to the item file.
        :param root: Path to the root directory containing either the features or the audio files.
        :param frequency: The feature frequency of the features / the output of the feature maker, in Hz.
            If it is not an integer, pass it as a string to avoid floating-point errors.
        :param feature_maker: Function that takes a path and returns a torch.Tensor. Defaults to ``None``, which
            loads each file with ``torch.load``.
        :param extension: The filename extension of the files to process in ``root``, default is ".pt".
            It must contain a dot.
        :param file_col: Column in the item file that contains the file identifiers: the path of each feature
            file relative to ``root``, without the extension. Default is "#file".
        :param onset_col: Column in the item file that contains the onset times, default is "onset".
        :param offset_col: Column in the item file that contains the offset times, default is "offset".
        :param dtype: Optional torch dtype for feature conversion. None preserves the input dtype.
        :param device: Device on which to store the features, such as "cpu" or "cuda:1".
            Defaults to CUDA if available, and CPU otherwise.
        :param progress: Whether to display a progress bar while building the dataset.
        """
        labels = read_labels(item, file_col, onset_col, offset_col)
        paths = find_all_files(root, extension)
        resolved = resolve_device(device)
        accessor = load_data_from_item(
            paths,
            labels,
            frequency,
            feature_maker or partial(torch.load, map_location="cpu"),
            file_col,
            onset_col,
            offset_col,
            resolved,
            dtype=dtype,
            progress=progress,
        )
        return cls(labels=labels, accessor=accessor)

    @classmethod
    def from_item_with_times(
        cls,
        item: str | Path,
        root_features: str | Path,
        root_times: str | Path,
        *,
        feature_maker: Callable[[str | Path], torch.Tensor] | None = None,
        time_maker: Callable[[str | Path], torch.Tensor] | None = None,
        extension: str = ".pt",
        file_col: str = "#file",
        onset_col: str = "onset",
        offset_col: str = "offset",
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        progress: bool = True,
    ) -> Self:
        """Create a dataset from an item file.

        Use arrays containing the times associated to the features instead of a given frequency.
        See :doc:`/items` for the format of the item file.

        :param item: Path to the item file.
        :param root_features: Path to the root directory containing either the features or the audio files.
        :param root_times: Path to the root directory containing the times arrays.
        :param feature_maker: Function that takes a path and returns a torch.Tensor. Defaults to ``None``, which
            loads each file with ``torch.load``.
        :param time_maker: Function that takes a path and returns a 1D torch.Tensor. Defaults to ``None``, which
            loads each file with ``torch.load``.
        :param extension: The filename extension of the files to process in ``root_features`` and ``root_times``,
            default is ".pt".
        :param file_col: Column in the item file that contains the file identifiers: the path of each feature
            file relative to ``root_features``, and of each times file relative to ``root_times``, without the
            extension. Default is "#file".
        :param onset_col: Column in the item file that contains the onset times, default is "onset".
        :param offset_col: Column in the item file that contains the offset times, default is "offset".
        :param dtype: Optional torch dtype for feature conversion. None preserves the input dtype.
        :param device: Device on which to store the features, such as "cpu" or "cuda:1".
            Defaults to CUDA if available, and CPU otherwise.
        :param progress: Whether to display a progress bar while building the dataset.
        """
        labels = read_labels(item, file_col, onset_col, offset_col)
        paths_feat = find_all_files(root_features, extension)
        paths_time = find_all_files(root_times, extension)
        resolved = resolve_device(device)
        indices, data = load_data_from_item_with_times(
            paths_feat,
            paths_time,
            labels,
            feature_maker or partial(torch.load, map_location="cpu"),
            time_maker or partial(torch.load, map_location="cpu"),
            file_col,
            onset_col,
            offset_col,
            resolved,
            dtype=dtype,
            progress=progress,
        )
        return cls(labels=labels, accessor=InMemoryAccessor(indices, data, resolved))

    @classmethod
    def from_item_and_units(
        cls,
        item: str | Path,
        units: str | Path,
        frequency: int | str | Decimal,
        *,
        audio_key: str = "audio",
        units_key: str = "units",
        file_col: str = "#file",
        onset_col: str = "onset",
        offset_col: str = "offset",
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        progress: bool = True,
    ) -> Self:
        """Create a dataset from an item file with the units all described in a single JSONL file.

        See :doc:`/items` for the format of the item file. Unlike :py:meth:`from_item`, which matches the path of
        each feature file relative to a root directory, the units are matched on the **base name** of their
        ``audio_key`` path, without directories nor extension: ``/data/dev-clean/84/84-121123-0000.flac`` is the
        ``#file`` ``84-121123-0000``. Those base names must therefore be unique in the units file.

        :param item: Path to the item file.
        :param units: Path to the JSONL file containing the units.
        :param frequency: The feature frequency, in Hz.
            If it is not an integer, pass it as a string to avoid floating-point errors.
        :param audio_key: Key in the JSONL file that contains the audio file paths (str), default is "audio".
        :param units_key: Key in the JSONL file that contains the units (list[int]), default is "units".
        :param file_col: Column in the item file that contains the audio file names, default is "#file".
        :param onset_col: Column in the item file that contains the onset times, default is "onset".
        :param offset_col: Column in the item file that contains the offset times, default is "offset".
        :param dtype: Optional torch dtype for feature conversion. None preserves the input dtype.
        :param device: Device on which to store the features, such as "cpu" or "cuda:1".
            Defaults to CUDA if available, and CPU otherwise.
        :param progress: Whether to display a progress bar while building the dataset.
        """
        labels = read_labels(item, file_col, onset_col, offset_col)
        units_df = (
            pl.scan_ndjson(units)
            .with_columns(pl.col(audio_key).str.replace(r"^.*[/\\]", "").str.replace(r"\.[^.]+$", ""))
            .collect()
        )

        if duplicated := sorted(units_df.filter(pl.col(audio_key).is_duplicated())[audio_key].unique()):
            msg = (
                f"Units contain duplicate audio identifiers after removing directories and extensions: "
                f"{duplicated[:10]}{' ...' if len(duplicated) > 10 else ''}. Units are matched on base names only."
            )
            raise InvalidItemFileError(msg)

        def feature_maker(idx: int) -> torch.Tensor:
            return torch.tensor(units_df[idx, units_key]).unsqueeze(1)

        mapping: dict[str, int] = dict(zip(units_df[audio_key], range(len(units_df)), strict=True))
        resolved = resolve_device(device)
        accessor = load_data_from_item(
            mapping,
            labels,
            frequency,
            feature_maker,
            file_col,
            onset_col,
            offset_col,
            resolved,
            dtype=dtype,
            progress=progress,
        )
        return cls(labels=labels, accessor=accessor)

    @classmethod
    def from_dataframe(
        cls,
        source: str | Path | pl.DataFrame | Mapping[str, Sequence[object]] | Iterable[Mapping[str, Any]],
        feature_columns: str | Collection[str],
        *,
        separator: str = ",",
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        """Create a dataset from any tabular source containing both the labels and the features.

        Accepted inputs for ``source``:

        - ``str`` or ``Path``: path to a CSV file (uses ``separator``). As with :py:meth:`from_item`, every label
          column is read as a string, so that distinct labels such as speakers ``01`` and ``1`` are not merged.
        - A polars or pandas ``DataFrame``.
        - ``Mapping[str, Sequence]`` (column name → values).
        - ``Iterable[Mapping]`` (sequence of row dictionaries).

        :param source: The tabular source. See above for accepted types.
        :param feature_columns: Column name or list of column names containing the features.
        :param separator: Separator used in the CSV file. Only relevant when ``source`` is a path.
        :param dtype: Optional torch dtype for feature conversion. None preserves the input dtype.
        :param device: Device on which to store the features, such as "cpu" or "cuda:1".
            Defaults to CUDA if available, and CPU otherwise.
        """
        if isinstance(source, (str, Path)):
            df = read_csv_labels_as_strings(source, separator, feature_columns)
        elif isinstance(source, pl.DataFrame):
            df = source
        elif _is_pandas_dataframe(source):
            df: pl.DataFrame = pl.from_pandas(source)  # ty: ignore[invalid-assignment]
        elif isinstance(source, Mapping):
            df = pl.from_dict(source)  # ty: ignore[invalid-argument-type]
        elif isinstance(source, Iterable):
            df = pl.from_dicts(source)
        else:
            msg = f"Type of given `source` in Dataset.from_dataframe is not valid: {type(source).__name__}"
            raise TypeError(msg)
        labels = df.select(cs.exclude(feature_columns))
        indices = {i: (i, i + 1) for i in range(len(labels))}
        features = df.select(feature_columns)
        resolved = resolve_device(device)
        data = prepare_features(features.to_torch(), resolved, dtype)
        return cls(labels=labels, accessor=InMemoryAccessor(indices, data, resolved))

    @classmethod
    def from_numpy(
        cls,
        features: ArrayLike,
        labels: pl.DataFrame | Mapping[str, Sequence[object]],
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        """Create a dataset from the features and the labels.

        Despite the name, ``features`` is not restricted to a numpy array: any input accepted by ``np.asarray``
        works (Python lists, tuples, CPU torch tensors via the ``__array__`` protocol, ...).
        CUDA tensors must be moved to CPU first.

        :param features: 2D array-like containing the features.
        :param labels: Dictionary of sequences, or polars/pandas DataFrame containing the labels.
        :param dtype: Optional torch dtype for feature conversion. None preserves the input dtype.
        :param device: Device on which to store the features, such as "cpu" or "cuda:1".
            Defaults to CUDA if available, and CPU otherwise.
        """
        array = np.asarray(features)
        if array.ndim != 2:
            msg = "features must be a two-dimensional array (rows, dimension)"
            raise ValueError(msg)
        if isinstance(labels, pl.DataFrame):
            labels_df = labels
        elif _is_pandas_dataframe(labels):
            labels_df: pl.DataFrame = pl.from_pandas(labels)  # ty: ignore[invalid-assignment]
        else:
            labels_df = pl.from_dict(labels)
        if len(array) != len(labels_df):
            msg = f"`features` and `labels` must have the same length, got {len(array)} and {len(labels_df)}"
            raise ValueError(msg)
        resolved = resolve_device(device)
        data = prepare_features(torch.tensor(array), resolved, dtype)  # A copy: the dataset never aliases `features`.
        indices = {i: (i, i + 1) for i in range(len(labels_df))}
        return cls(labels=labels_df, accessor=InMemoryAccessor(indices, data, resolved))
