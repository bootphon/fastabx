"""Safety checks for the public API."""

from itertools import chain
from numbers import Integral

import polars as pl
import torch
from torch import Tensor

__all__ = [
    "DuplicateConditionsError",
    "EmptyDataPointsError",
    "EmptyDatasetError",
    "EmptyTaskError",
    "InputTypeError",
    "InvalidCellError",
    "InvalidDatasetError",
    "InvalidFeatureDtypeError",
    "InvalidFeaturesError",
    "InvalidLevelsError",
    "InvalidSubsamplingError",
    "LabelReservedNameError",
    "LabelSuffixError",
    "MissingLabelError",
    "NaNDistanceError",
    "NonContiguousIndicesError",
    "PrecomputedCellsError",
    "UnknownConditionError",
]


class InvalidDatasetError(ValueError):
    """Dataset labels and accessor rows do not agree."""


class InvalidFeaturesError(ValueError):
    """Feature dimensions or accessor slice boundaries are invalid."""


class InvalidFeatureDtypeError(TypeError):
    """A continuous operation received an unsupported feature dtype."""

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__(
            f"Normalization and pooling require floating-point features, got {dtype}. "
            "Pass dtype=torch.float32 or dtype=torch.float64 to the Dataset constructor. "
            "Use 'identical' to compare discrete integer units."
        )


def verify_feature_shape(data: Tensor, dimension: int | None = None) -> None:
    """Features must be a matrix with a positive, consistent feature dimension."""
    if data.ndim != 2 or data.size(1) == 0 or (dimension is not None and data.size(1) != dimension):
        msg = f"Features must have shape (frames, dimension) with a positive consistent dimension, got {data.shape}."
        raise InvalidFeaturesError(msg)


def verify_continuous_dtype(*data: Tensor) -> None:
    """Require floating-point inputs for normalization and pooling; backend support may vary."""
    for tensor in data:
        if not tensor.is_floating_point():
            raise InvalidFeatureDtypeError(tensor.dtype)


class NaNDistanceError(ValueError):
    """A distance between two sequences is NaN, so the ABX decision on it is undefined."""

    def __init__(self) -> None:
        super().__init__(
            "Some distances between sequences are NaN. The ABX decision cannot be made on them: counting them as "
            "ties would silently bias the score. With 'kl_symmetric', the features must be probability "
            "distributions (non-negative); a custom distance or alignment must not return NaN."
        )


def verify_no_nan_distance(*distances: Tensor) -> None:
    """Reject NaN distances, which ``torch.sign`` would otherwise turn into ties."""
    if any(torch.isnan(d).any() for d in distances):
        raise NaNDistanceError


# Columns that every cells DataFrame has, besides the conditions of the task.
CELL_INDEX_COLUMNS = ("index_a", "index_b", "index_x")

NDIM = 3
MIN_A_LEN = 2  # Minimum length of A in the ABX task.
INVALID_COLUMN_SUFFIX = ("_a", "_b", "_x")
INVALID_COLUMN_NAMES = {
    "description",
    "header",
    "index",
    "is_valid",
    "len",
    "score",
    "size",
    "__cell",
    "__group",
    "__lookup",
    "__pos",
    "__triplet",
}


class LabelReservedNameError(ValueError):
    """Invalid name for a condition."""

    def __init__(self, name: str) -> None:
        super().__init__(f"Invalid label: {name}. This name is reserved for internal computations.")


class LabelSuffixError(ValueError):
    """Invalid suffix for a condition."""

    def __init__(self, name: str) -> None:
        super().__init__(f"Invalid label: {name}. Cannot end by _a, _b, or _x.")


class EmptyDataPointsError(ValueError):
    """Empty data points in the dataset."""

    max_print_size: int = 10

    def __init__(self, empty: list[str]) -> None:
        super().__init__(
            f"{len(empty)} empty elements were found in the dataset (with indices ["
            + ", ".join(empty[: self.max_print_size])
            + (", ..." if len(empty) > self.max_print_size else "")
            + "])"
        )


class DuplicateConditionsError(ValueError):
    """Duplicate conditions found."""


class InputTypeError(TypeError):
    """All conditions should be strings."""

    def __init__(self, expected: type, received: type) -> None:
        super().__init__(f"Should be an instance of {expected}, not {received}")


class EmptyDatasetError(ValueError):
    """The dataset holds no datapoint at all."""

    def __init__(self) -> None:
        super().__init__("The dataset is empty. Check the path to the features and the labels.")


class NonContiguousIndicesError(ValueError):
    """The accessor indices are not exactly ``range(len(indices))``."""

    def __init__(self, count: int, lowest: int, highest: int) -> None:
        super().__init__(
            f"The keys of `indices` must be exactly the row numbers 0 to {count - 1} of `Dataset.labels`, "
            f"but {count} keys were given, ranging from {lowest} to {highest}."
        )


def are_integral(types: set[type]) -> bool:
    """Whether all those types are integers. Booleans are not, although they are a subclass of ``int``."""
    return all(issubclass(t, Integral) and t is not bool for t in types)


def verify_empty_datapoints(indices: dict[int, tuple[int, int]]) -> None:
    """Check that there is at least one datapoint, that the indices cover every row exactly once, and none is empty."""
    if not indices:
        raise EmptyDatasetError
    if not are_integral({type(index) for index in indices}):
        msg = "Accessor indices must be integer row numbers."
        raise InvalidDatasetError(msg)
    lowest, highest = min(indices), max(indices)
    if lowest != 0 or highest != len(indices) - 1:
        raise NonContiguousIndicesError(len(indices), lowest, highest)
    if not are_integral({type(bound) for frontiers in indices.values() for bound in frontiers}):
        msg = "Accessor slice boundaries must be integers."
        raise InvalidFeaturesError(msg)
    if empty := [str(key) for key, (start, end) in indices.items() if end <= start]:
        raise EmptyDataPointsError(empty)


def verify_task_conditions(conditions: list[str]) -> None:
    """Conditions should be unique strings."""
    for cond in conditions:
        if not isinstance(cond, str):
            raise InputTypeError(str, type(cond))
    if len(conditions) != len(set(conditions)):
        raise DuplicateConditionsError


class UnknownConditionError(ValueError):
    """A condition is not a column of ``Dataset.labels``."""

    def __init__(self, missing: list[str], available: list[str]) -> None:
        names = ", ".join(repr(name) for name in missing)
        super().__init__(
            f"No column named {names} in `Dataset.labels`. Every ON, BY and ACROSS condition must be one "
            f"of: {available}. The usual cause is a typo, or labels built without the column at all."
        )


def verify_conditions_exist(columns: list[str], conditions: list[str]) -> None:
    """Every condition must be a column of the labels."""
    missing = [c for c in conditions if c not in columns]
    if missing:
        raise UnknownConditionError(missing, columns)


class MissingLabelError(ValueError):
    """A condition column has missing (null) values."""

    def __init__(self, missing: dict[str, int]) -> None:
        counts = ", ".join(f"{name!r} ({count} rows)" for name, count in missing.items())
        super().__init__(
            f"Missing (null) labels in condition column(s) {counts}. Every ON, BY and ACROSS condition must be "
            f"set for every row: a null never matches another value, so these rows would be silently left out of "
            f"every cell. Fill them with an explicit value (e.g. `labels.with_columns(pl.col(name).fill_null(...))`), "
            f"or remove these rows before building the Dataset."
        )


def verify_dataset_labels(df: pl.DataFrame) -> None:
    """Check the column labels: allowed names, and no missing values."""
    for col in df.schema:
        if col in INVALID_COLUMN_NAMES:
            raise LabelReservedNameError(col)
        if col.endswith(INVALID_COLUMN_SUFFIX):
            raise LabelSuffixError(col)
    missing = {name: count for name, count in df.null_count().row(0, named=True).items() if count > 0}
    if missing:
        raise MissingLabelError(missing)


class EmptyTaskError(ValueError):
    """No cell could be built for the given conditions."""

    def __init__(self, on: str, by: list[str], across: list[str]) -> None:
        conditions = f"ON({on})"
        if by:
            conditions += f", BY({', '.join(by)})"
        if across:
            conditions += f", ACROSS({', '.join(across)})"
        super().__init__(
            f"The task has no cell: no triplet satisfies {conditions}. A cell needs two different values "
            f"of the ON condition among datapoints that share the same BY values, with at least 2 "
            f"instances available for A. The usual causes are a BY condition that is redundant with the "
            f"ON condition (so each group holds a single ON value), or a corpus too small for the "
            f"conditions asked for."
        )


def verify_task_is_not_empty(num_cells: int, on: str, by: list[str], across: list[str]) -> None:
    """Reject a task without cells: it cannot be scored, and collapsing it would average nothing."""
    if num_cells == 0:
        raise EmptyTaskError(on, by, across)


class PrecomputedCellsError(ValueError):
    """The precomputed cells DataFrame is not shaped like what ``Task`` expects."""


def verify_precomputed_cells(cells: pl.DataFrame, num_items: int, *, is_symmetric: bool) -> None:
    """Check that a user-supplied cells DataFrame is usable by ``Task.from_cells``.

    Verifies the required columns are present, that the index columns hold lists of integers, that
    no index list is empty, that every referenced row is in ``range(num_items)``, and, when
    ``is_symmetric``, that ``index_a`` equals ``index_x`` row by row (symmetric scoring drops the
    matrix diagonal and so requires X and A to be the same set in the same order) and that every
    ``index_a`` holds at least ``MIN_A_LEN`` rows.
    """
    missing = [c for c in CELL_INDEX_COLUMNS if c not in cells.columns]
    if missing:
        msg = f"Precomputed cells are missing required columns: {missing}"
        raise PrecomputedCellsError(msg)
    if cells.is_empty():
        msg = "Precomputed cells are empty: a task needs at least one cell to be scored."
        raise PrecomputedCellsError(msg)
    for col in CELL_INDEX_COLUMNS:
        dtype = cells.schema[col]
        if not (isinstance(dtype, pl.List) and dtype.inner.is_integer()):
            msg = f"Column {col!r} must be a list of integers, got {dtype}"
            raise PrecomputedCellsError(msg)
        if cells.select(
            (pl.col(col).is_null() | pl.col(col).list.eval(pl.element().is_null()).list.any()).any()
        ).item():
            msg = f"Column {col!r} must not contain null lists or null indices"
            raise PrecomputedCellsError(msg)
    empty_cols = [col for col in CELL_INDEX_COLUMNS if (cells[col].list.len() == 0).any()]
    if empty_cols:
        msg = f"Precomputed cells contain empty index lists in column(s): {empty_cols}"
        raise PrecomputedCellsError(msg)
    if is_symmetric:
        if cells.select((pl.col("index_a") != pl.col("index_x")).any()).item():
            msg = "Symmetric precomputed cells require index_a == index_x for every row (X and A must be the same set)"
            raise PrecomputedCellsError(msg)
        if cells.select((pl.col("index_a").list.len() < MIN_A_LEN).any()).item():
            msg = (
                f"Symmetric precomputed cells require at least {MIN_A_LEN} rows in 'index_a' (scoring drops "
                f"the diagonal, so a cell with a single A has no triplet left to score)"
            )
            raise PrecomputedCellsError(msg)
    # Every list holds at least one index and no null, so the bounds are always defined.
    lowest = min(cells.select(pl.col(col).list.min().min()).item() for col in CELL_INDEX_COLUMNS)
    highest = max(cells.select(pl.col(col).list.max().max()).item() for col in CELL_INDEX_COLUMNS)
    if lowest < 0:
        msg = f"Precomputed cells contain negative indices (min={lowest})"
        raise PrecomputedCellsError(msg)
    if highest >= num_items:
        msg = f"Precomputed cells reference index {highest} but the dataset only has {num_items} items"
        raise PrecomputedCellsError(msg)


def is_integer(value: object) -> bool:
    """Whether ``value`` is an integer, Python or NumPy, but not a boolean."""
    return are_integral({type(value)})


def verify_subsampler_params(*sizes: int, seed: int) -> None:
    """Sizes must be integers of at least ``MIN_A_LEN``, and the seed an integer."""
    for size in sizes:
        if not is_integer(size):
            raise InputTypeError(int, type(size))
        if size < MIN_A_LEN:
            msg = f"Subsampling sizes must be at least {MIN_A_LEN} (a cell needs two items to compare), not {size}"
            raise ValueError(msg)
    if not is_integer(seed):
        raise InputTypeError(int, type(seed))


def verify_bootstrap_params(n_replicates: int, *, seed: int) -> None:
    """The number of replicates must be a positive integer, and the seed a non-negative one."""
    for name, value, lowest in (("n_replicates", n_replicates, 1), ("seed", seed, 0)):
        if not is_integer(value):
            raise InputTypeError(int, type(value))
        if value < lowest:
            msg = f"{name} must be at least {lowest}, not {value}"
            raise ValueError(msg)


class InvalidSubsamplingError(ValueError):
    """A subsampler returned cells that cannot be scored."""


def verify_subsampled_cells(cells: pl.DataFrame, *, is_symmetric: bool) -> None:
    """Check that the cells still have triplets to score, whatever a custom subsampler did.

    In symmetric cells, scoring drops the diagonal, so A and X must be the same and have at least ``MIN_A_LEN`` items.
    """
    for col in CELL_INDEX_COLUMNS:
        min_len = MIN_A_LEN if is_symmetric and col != "index_b" else 1
        too_small = (cells[col].list.len().fill_null(0) < min_len).sum()
        if too_small:
            msg = f"After subsampling, {too_small} cells have less than {min_len} datapoints in {col!r}"
            raise InvalidSubsamplingError(msg)
    if is_symmetric and (cells["index_a"] != cells["index_x"]).any():
        msg = "After subsampling, A and X must still be the same set in a task without across conditions"
        raise InvalidSubsamplingError(msg)


class InvalidCellError(ValueError):
    """The cell is not built correctly."""


def verify_cell(a_sa: tuple[Tensor, Tensor], b_sb: tuple[Tensor, Tensor], x_sx: tuple[Tensor, Tensor]) -> None:
    """Assert the integrity of a cell."""
    (a, sa), (b, sb), (x, sx) = a_sa, b_sb, x_sx
    if not a.ndim == b.ndim == x.ndim == NDIM:
        msg = "A, B, and X should be tensors with 3 dimensions"
        raise InvalidCellError(msg)
    if not a.size(2) == b.size(2) == x.size(2):
        msg = "A, B, and X should have the same feature dimension"
        raise InvalidCellError(msg)
    if not (a.size(0) == sa.size(0) and b.size(0) == sb.size(0) and x.size(0) == sx.size(0)):
        msg = "Invalid size specification"
        raise InvalidCellError(msg)


class InvalidLevelsError(ValueError):
    """Levels are not well formatted."""


def verify_score_levels(columns: list[str], levels: list[tuple[str, ...]]) -> None:
    """Levels should be unique columns of the DataFrame."""
    all_levels = list(chain.from_iterable(levels))
    unique_levels = set(all_levels)
    if len(all_levels) != len(unique_levels):
        msg = "levels should not contain duplicates"
        raise InvalidLevelsError(msg)
    if not unique_levels.issubset(set(columns)):
        msg = "levels should be columns of the DataFrame"
        raise InvalidLevelsError(msg)
