"""Load the features of the items listed in an item file."""

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import NamedTuple, Self

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from fastabx.accessor import InMemoryAccessor
from fastabx.limits import Limits
from fastabx.utils import hide_progress, with_librilight_bug
from fastabx.verify import EmptyDatasetError, InvalidFeaturesError, verify_feature_shape

__all__ = [
    "EmptyFeaturesError",
    "FeaturesSizeError",
    "FrequencyTypeError",
    "InvalidItemFileError",
    "InvalidTimesError",
    "NonFiniteError",
    "TimesArrayDimensionError",
    "TimesArrayFrontiersError",
]


class ItemColumns(NamedTuple):
    """Names of the columns of an item file that locate its items."""

    file: str = "#file"
    onset: str = "onset"
    offset: str = "offset"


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


def read_labels(item: str | Path, columns: ItemColumns) -> pl.DataFrame:
    """Return the labels from the path to the item file."""
    match ext := Path(item).suffix:
        case ".item":
            df = pl.read_csv(item, separator=" ", infer_schema=False)
        case ".csv":
            df = pl.read_csv(item, infer_schema=False)
        case ".jsonl" | ".ndjson":
            df = pl.read_ndjson(item, schema_overrides=dict.fromkeys(columns, pl.String))
        case _:
            msg = f"File extension {ext} is not supported. Supported extensions are .item, .csv, .jsonl, .ndjson."
            raise InvalidItemFileError(msg)
    if df.is_empty():
        raise EmptyDatasetError
    if missing := set(columns) - set(df.columns):
        msg = f"Item metadata is missing required columns: {sorted(missing)}"
        raise InvalidItemFileError(msg)
    return df.with_columns(parse_times(df[columns.onset]), parse_times(df[columns.offset]))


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


def read_units(units: str | Path, audio_key: str, units_key: str) -> dict[str, pl.Series]:
    """Return the units of each audio file of a JSONL file, by base name: without directories nor extension."""
    df = (
        pl.scan_ndjson(units)
        .with_columns(pl.col(audio_key).str.replace(r"^.*[/\\]", "").str.replace(r"\.[^.]+$", ""))
        .collect()
    )
    if duplicated := sorted(df.filter(pl.col(audio_key).is_duplicated())[audio_key].unique()):
        msg = (
            f"Units contain duplicate audio identifiers after removing directories and extensions: "
            f"{duplicated[:10]}{' ...' if len(duplicated) > 10 else ''}. Units are matched on base names only."
        )
        raise InvalidItemFileError(msg)
    return dict(zip(df[audio_key], df[units_key], strict=True))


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


def item_frontiers(frequency: int | str | Decimal, columns: ItemColumns) -> tuple[pl.Expr, pl.Expr]:
    """``start`` and ``end`` columns: the ``[start, end[`` frontiers of each item in the features of its file."""
    frequency = decimal_frequency(frequency)
    start = (pl.col(columns.onset) * frequency - Decimal("0.5")).ceil().cast(pl.Int64).alias("start")
    end = (pl.col(columns.offset) * frequency - Decimal("0.5")).floor().cast(pl.Int64).alias("end")
    if not with_librilight_bug():
        end += 1
    return start, end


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


def verify_files_found(to_find: Collection[str], found: Collection[str]) -> None:
    """Every file named in the item file must have been found."""
    missing = set(to_find) - set(found)
    if missing:
        msg = (
            f"{len(missing)} files missing to build the Dataset. "
            f"Only {len(set(to_find)) - len(missing)} out of {len(set(to_find))} have been found. "
            "Make sure to use the correct directory and file extension."
        )
        raise FileNotFoundError(msg)


class NonFiniteError(ValueError):
    """To raise if non-finite features have been found."""

    def __init__(self, fileid: str | None = None) -> None:
        source = "tabular input" if fileid is None else f"file '{fileid}'"
        super().__init__(f"Non-finite values detected in features for {source}")


def verify_intervals(labels: pl.DataFrame, columns: ItemColumns) -> None:
    """Reject empty metadata and invalid intervals; both boundaries are inclusive."""
    if labels.is_empty():
        raise EmptyDatasetError
    onset, offset = pl.col(columns.onset), pl.col(columns.offset)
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


class InvalidTimesError(ValueError):
    """Timestamps must be finite, sorted, and match the feature frame count."""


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

        :param files: The number of the file of each item, from 0. The items can be in any order.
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

    Files are first copied one after the other in a block, of at least ``Limits.loading_block_bytes``. Once it is
    full, it is checked, moved to the device, and all its frames to keep are gathered at once. This is much cheaper
    than doing it for every file. The output is allocated when the first file gives the feature dimension and dtype.

    :param total: The total number of frames to keep.
    :param device: The device of the output.
    :param dtype: The dtype of the output, or ``None`` to keep the one of the features.
    """

    def __init__(self, total: int, device: torch.device, dtype: torch.dtype | None) -> None:
        self.total = total
        self.device = device
        self.dtype = dtype
        self.data: torch.Tensor | None = None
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
            self.data = torch.empty((self.total, features.size(1)), dtype=dtype, device=self.device)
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
        frames = max(size, Limits.loading_block_bytes // (features.size(1) * features.element_size()))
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
        if self.data is None:
            raise EmptyDatasetError
        return InMemoryAccessor(indices, self.data, self.device)

    def _verify_finite(self, block: torch.Tensor) -> None:
        """Raise an error that names the first file of the block with non-finite features, if there is one."""
        if torch.isfinite(block).all():
            return
        for fileid, start, end in self._files:
            if not torch.isfinite(block[start:end]).all():
                raise NonFiniteError(fileid)


def load_items[T](
    mapping: Mapping[str, T],
    fileids: pl.Series,
    starts: np.ndarray,
    ends: np.ndarray,
    feature_maker: Callable[[T], torch.Tensor],
    device: torch.device,
    *,
    dtype: torch.dtype | None,
    progress: bool,
) -> InMemoryAccessor:
    """Load in memory on ``device`` the features of each item, given the file and the frames it covers.

    Only the frames that belong to an item are kept, once each (see :py:class:`SharedFrames`). The output tensor is
    allocated once, and filled by a :py:class:`FrameWriter`: besides it, only one file and one block of files are held.

    :param mapping: What to give to ``feature_maker`` for each file.
    :param fileids: The file of each item.
    :param starts: The start of each item in the features of its file, non-negative.
    :param ends: The end of each item in the features of its file, after its start.
    """
    names = fileids.unique().sort()
    verify_files_found(names.to_list(), mapping)
    files = fileids.replace_strict(names, range(len(names)), return_dtype=pl.Int64).to_numpy()
    frames = SharedFrames.from_items(files, starts, ends)
    last_runs = frames.per_file.cumsum().tolist()
    writer = FrameWriter(int((frames.ends - frames.starts).sum()), device, dtype)
    progress_bar = tqdm(names, desc="Building dataset", disable=hide_progress(progress=progress))
    for fileid, first_run, last_run in zip(progress_bar, [0, *last_runs[:-1]], last_runs, strict=True):
        features = feature_maker(mapping[fileid])
        verify_feature_shape(features)
        size = features.size(0)
        if frames.ends[last_run - 1] > size:  # The runs are sorted, so the last one has the largest end of the file.
            item = np.flatnonzero((fileids == fileid).to_numpy() & (ends > size))[0]
            raise FeaturesSizeError(fileid, int(starts[item]), int(ends[item]), size)
        writer.add(fileid, features, frames.starts[first_run:last_run], frames.ends[first_run:last_run])
    lefts, rights = frames.item_starts, frames.item_starts + ends - starts
    return writer.accessor(dict(enumerate(zip(lefts.tolist(), rights.tolist(), strict=True))))


def load_data_from_item[T](
    mapping: Mapping[str, T],
    labels: pl.DataFrame,
    frequency: int | str | Decimal,
    feature_maker: Callable[[T], torch.Tensor],
    columns: ItemColumns,
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
    progress: bool = True,
) -> InMemoryAccessor:
    """Load all data in memory on ``device``, for features at a constant frequency."""
    verify_intervals(labels, columns)
    frontiers = labels.select(item_frontiers(frequency, columns))
    empty = labels.filter(frontiers["end"] <= frontiers["start"])
    if not empty.is_empty():
        raise EmptyFeaturesError(empty.select(columns))
    starts, ends = frontiers["start"].to_numpy(), frontiers["end"].to_numpy()
    return load_items(
        mapping, labels[columns.file], starts, ends, feature_maker, device, dtype=dtype, progress=progress
    )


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


def read_times[T](
    source: T, time_maker: Callable[[T], torch.Tensor], fileid: str, decimals: int | None
) -> torch.Tensor:
    """Return the timestamps of a file, checked and rounded to ``decimals``, on CPU."""
    times = time_maker(source).detach().to(device="cpu", dtype=torch.float64)
    if times.ndim != 1:
        raise TimesArrayDimensionError
    if not torch.isfinite(times).all():
        msg = f"Timestamps for {fileid!r} must be finite."
        raise InvalidTimesError(msg)
    if (times[1:] < times[:-1]).any():
        msg = f"Timestamps for {fileid!r} must be sorted in non-decreasing order."
        raise InvalidTimesError(msg)
    return times if decimals is None else times.round(decimals=decimals)


def load_data_from_item_with_times[T](
    paths_features: Mapping[str, T],
    paths_times: Mapping[str, T],
    labels: pl.DataFrame,
    feature_maker: Callable[[T], torch.Tensor],
    time_maker: Callable[[T], torch.Tensor],
    columns: ItemColumns,
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
    progress: bool = True,
) -> InMemoryAccessor:
    """Load all data in memory on ``device``, using features and times array.

    The times of all the files are read first, to know which frames to keep before reading any feature.
    """
    verify_intervals(labels, columns)
    verify_files_found(labels[columns.file].unique().to_list(), set(paths_features) & set(paths_times))
    scales = [kind.scale for kind in labels[[columns.onset, columns.offset]].dtypes if isinstance(kind, pl.Decimal)]
    decimals = max(scales) if len(scales) == 2 else None
    by_file = (
        labels.select(columns)
        .with_row_index()
        .group_by(columns.file, maintain_order=True)
        .agg("index", columns.onset, columns.offset)
    )
    starts, ends = np.empty(len(labels), dtype=np.int64), np.empty(len(labels), dtype=np.int64)
    num_frames: dict[str, int] = {}
    for fileid, indices, onsets, offsets in tqdm(
        by_file.iter_rows(), desc="Reading times", total=len(by_file), disable=hide_progress(progress=progress)
    ):
        times = read_times(paths_times[fileid], time_maker, fileid, decimals)
        num_frames[fileid] = len(times)
        starts[indices], ends[indices] = frames_between(times, onsets, offsets)
        for index, onset, offset in zip(indices, onsets, offsets, strict=True):
            if ends[index] <= starts[index]:
                raise TimesArrayFrontiersError(fileid, float(onset), float(offset))

    def aligned_features(fileid: str) -> torch.Tensor:
        features = feature_maker(paths_features[fileid])
        verify_feature_shape(features)
        if features.size(0) != num_frames[fileid]:
            msg = (
                f"Timestamps for {fileid!r} must have one entry per feature frame, got {num_frames[fileid]} "
                f"timestamps for {features.size(0)} frames."
            )
            raise InvalidTimesError(msg)
        return features

    names = {fileid: fileid for fileid in num_frames}
    return load_items(
        names, labels[columns.file], starts, ends, aligned_features, device, dtype=dtype, progress=progress
    )
