"""The ``Dataset`` class: labels, and access to the features they describe."""

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any, Self, cast

import numpy as np
import polars as pl
import polars.selectors as cs
import torch

from fastabx.accessor import Accessor, ArrayLike, InMemoryAccessor, single_frame_indices
from fastabx.loading import (
    InvalidItemFileError,
    ItemColumns,
    NonFiniteError,
    find_all_files,
    load_data_from_item,
    load_data_from_item_with_times,
    read_labels,
)
from fastabx.utils import resolve_device
from fastabx.verify import InvalidDatasetError, verify_feature_shape

__all__ = ["Dataset"]


def _from_pandas(obj: object) -> pl.DataFrame | None:
    """Convert ``obj`` to polars if it is a pandas DataFrame, checked without importing pandas. ``None`` otherwise."""
    cls = type(obj)
    if cls.__name__ == "DataFrame" and cls.__module__.split(".", 1)[0] == "pandas":
        return cast("pl.DataFrame", pl.from_pandas(obj))
    return None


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


def prepare_features(features: torch.Tensor, device: torch.device, dtype: torch.dtype | None) -> torch.Tensor:
    """Validate tabular features before and after an explicit dtype conversion."""
    verify_feature_shape(features)
    if not torch.isfinite(features).all():
        raise NonFiniteError
    converted = features.detach().to(device=device, dtype=dtype)
    if converted.dtype != features.dtype and not torch.isfinite(converted).all():
        raise NonFiniteError
    return converted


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
        columns = ItemColumns(file_col, onset_col, offset_col)
        labels = read_labels(item, columns)
        paths = find_all_files(root, extension)
        resolved = resolve_device(device)
        accessor = load_data_from_item(
            paths,
            labels,
            frequency,
            feature_maker or partial(torch.load, map_location="cpu"),
            columns,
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
        columns = ItemColumns(file_col, onset_col, offset_col)
        labels = read_labels(item, columns)
        paths_feat = find_all_files(root_features, extension)
        paths_time = find_all_files(root_times, extension)
        resolved = resolve_device(device)
        accessor = load_data_from_item_with_times(
            paths_feat,
            paths_time,
            labels,
            feature_maker or partial(torch.load, map_location="cpu"),
            time_maker or partial(torch.load, map_location="cpu"),
            columns,
            resolved,
            dtype=dtype,
            progress=progress,
        )
        return cls(labels=labels, accessor=accessor)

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
        columns = ItemColumns(file_col, onset_col, offset_col)
        labels = read_labels(item, columns)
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
            columns,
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
        elif (converted := _from_pandas(source)) is not None:
            df = converted
        elif isinstance(source, Mapping):
            df = pl.from_dict(source)  # ty: ignore[invalid-argument-type]
        elif isinstance(source, Iterable):
            df = pl.from_dicts(source)
        else:
            msg = f"Type of given `source` in Dataset.from_dataframe is not valid: {type(source).__name__}"
            raise TypeError(msg)
        labels = df.select(cs.exclude(feature_columns))
        resolved = resolve_device(device)
        data = prepare_features(df.select(feature_columns).to_torch(), resolved, dtype)
        return cls(labels=labels, accessor=InMemoryAccessor(single_frame_indices(len(labels)), data, resolved))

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
        elif (converted := _from_pandas(labels)) is not None:
            labels_df = converted
        else:
            labels_df = pl.from_dict(labels)
        if len(array) != len(labels_df):
            msg = f"`features` and `labels` must have the same length, got {len(array)} and {len(labels_df)}"
            raise ValueError(msg)
        resolved = resolve_device(device)
        data = prepare_features(torch.tensor(array), resolved, dtype)  # A copy: the dataset never aliases `features`.
        return cls(labels=labels_df, accessor=InMemoryAccessor(single_frame_indices(len(array)), data, resolved))
