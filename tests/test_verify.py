"""Tests for ``fastabx.verify``, and for the exceptions of the public API."""

import re
from pathlib import Path

import polars as pl
import pytest
import torch

from fastabx import Dataset, Task
from fastabx.accessor import InMemoryAccessor
from fastabx.verify import (
    INVALID_COLUMN_NAMES,
    NDIM,
    DuplicateConditionsError,
    EmptyDataPointsError,
    EmptyDatasetError,
    InputTypeError,
    InvalidCellError,
    InvalidLevelsError,
    LabelReservedNameError,
    LabelSuffixError,
    NonContiguousIndicesError,
    PrecomputedCellsError,
    UnknownConditionError,
    verify_cell,
    verify_conditions_exist,
    verify_dataset_labels,
    verify_empty_datapoints,
    verify_precomputed_cells,
    verify_score_levels,
    verify_task_conditions,
)


def test_verify_task_conditions_duplicate_raises() -> None:
    with pytest.raises(DuplicateConditionsError):
        verify_task_conditions(["a", "a", "b"])


def test_verify_task_conditions_non_string_raises() -> None:
    with pytest.raises(InputTypeError):
        verify_task_conditions([1, "a"])  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("name", sorted(INVALID_COLUMN_NAMES))
def test_verify_dataset_labels_reserved_name(name: str) -> None:
    with pytest.raises(LabelReservedNameError, match=name):
        verify_dataset_labels(pl.DataFrame({name: [0]}))


def test_reserved_names_are_the_documented_ones() -> None:
    api = (Path(__file__).parents[1] / "docs" / "api.md").read_text(encoding="utf-8")
    section = api.split("{ #reserved-labels }")[1].split("and it cannot end with")[0].split("named ")[1]
    assert set(re.findall(r"`(\w+)`", section)) == INVALID_COLUMN_NAMES


@pytest.mark.parametrize("name", ["len", "header", "description"])
def test_names_of_the_columns_of_the_cells_are_reserved(tiny_dataset: Dataset, name: str) -> None:
    """They would collide with the columns that ``Task`` adds, but only when they are used as conditions."""
    dataset = Dataset(tiny_dataset.labels.rename({"context": name}), tiny_dataset.accessor)
    with pytest.raises(LabelReservedNameError, match=name):
        Task(dataset, on="phone", by=[name])
    assert len(Task(dataset, on="phone", by=["speaker"])) > 0


def test_verify_dataset_labels_invalid_suffix() -> None:
    df = pl.DataFrame({"phone_a": ["x"]})
    with pytest.raises(LabelSuffixError):
        verify_dataset_labels(df)


def test_verify_empty_datapoints() -> None:
    indices = {0: (0, 5), 1: (5, 5), 2: (5, 10), 3: (10, 9)}
    with pytest.raises(EmptyDataPointsError) as exc:
        verify_empty_datapoints(indices)
    msg = str(exc.value)
    assert "1" in msg
    assert "3" in msg


def test_verify_empty_datapoints_truncates_long_list() -> None:
    indices = dict.fromkeys(range(20), (0, 0))
    with pytest.raises(EmptyDataPointsError, match=r"\.\.\."):
        verify_empty_datapoints(indices)


def test_verify_empty_datapoints_rejects_empty_mapping() -> None:
    """An accessor with no datapoint at all is rejected here, rather than crashing on ``max(())`` below."""
    with pytest.raises(EmptyDatasetError, match="empty"):
        verify_empty_datapoints({})


@pytest.mark.parametrize(
    "indices",
    [
        {0: (0, 1), 2: (1, 2)},  # gap at 1
        {1: (0, 1), 2: (1, 2)},  # does not start at 0
        {0: (0, 1), 5: (1, 2)},  # highest beyond len - 1
    ],
)
def test_verify_empty_datapoints_rejects_non_contiguous(indices: dict[int, tuple[int, int]]) -> None:
    with pytest.raises(NonContiguousIndicesError):
        verify_empty_datapoints(indices)


def test_non_contiguous_indices_rejected_by_accessor() -> None:
    """A gap must raise rather than silently make the missing rows read as empty."""
    with pytest.raises(NonContiguousIndicesError):
        InMemoryAccessor({0: (0, 1), 2: (1, 2)}, torch.zeros(2, 3), torch.device("cpu"))


def test_verify_score_levels_duplicates() -> None:
    with pytest.raises(InvalidLevelsError, match="duplicates"):
        verify_score_levels(["x", "y"], [("x",), ("x",)])


def _good_cells() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "header": ["h"],
            "description": ["d"],
            "index_a": [[0, 1]],
            "index_b": [[2]],
            "index_x": [[0, 1]],
        }
    )


def test_verify_precomputed_cells_accepts_well_formed() -> None:
    verify_precomputed_cells(_good_cells(), num_items=3, is_symmetric=True)


def test_verify_precomputed_cells_missing_column() -> None:
    bad = _good_cells().drop("description")
    with pytest.raises(PrecomputedCellsError, match="description"):
        verify_precomputed_cells(bad, num_items=3, is_symmetric=True)


def test_verify_precomputed_cells_wrong_index_dtype() -> None:
    bad = _good_cells().with_columns(pl.col("index_a").cast(pl.List(pl.Float64)))
    with pytest.raises(PrecomputedCellsError, match="list of integers"):
        verify_precomputed_cells(bad, num_items=3, is_symmetric=True)


def test_verify_precomputed_cells_negative_index() -> None:
    bad = pl.DataFrame(
        {
            "header": ["h"],
            "description": ["d"],
            "index_a": [[-1, 0]],
            "index_b": [[1]],
            "index_x": [[0]],
        }
    )
    with pytest.raises(PrecomputedCellsError, match="negative"):
        verify_precomputed_cells(bad, num_items=3, is_symmetric=False)


def test_verify_precomputed_cells_out_of_range() -> None:
    with pytest.raises(PrecomputedCellsError, match="only has 2"):
        verify_precomputed_cells(_good_cells(), num_items=2, is_symmetric=True)


def test_verify_precomputed_cells_empty_index_list() -> None:
    bad = pl.DataFrame(
        {
            "header": ["h"],
            "description": ["d"],
            "index_a": pl.Series([[]], dtype=pl.List(pl.Int64)),
            "index_b": [[1]],
            "index_x": pl.Series([[]], dtype=pl.List(pl.Int64)),
        }
    )
    with pytest.raises(PrecomputedCellsError, match="empty index lists"):
        verify_precomputed_cells(bad, num_items=3, is_symmetric=False)


def test_verify_precomputed_cells_symmetric_requires_a_equals_x() -> None:
    bad = _good_cells().with_columns(pl.col("index_a").list.reverse().alias("index_x"))  # [1, 0] != [0, 1]
    with pytest.raises(PrecomputedCellsError, match="index_a == index_x"):
        verify_precomputed_cells(bad, num_items=3, is_symmetric=True)
    # The very same cells are fine for an asymmetric task.
    verify_precomputed_cells(bad, num_items=3, is_symmetric=False)


def test_verify_precomputed_cells_symmetric_requires_two_a() -> None:
    """A symmetric cell with a single A has no triplet left once the diagonal is dropped."""
    bad = pl.DataFrame(
        {
            "header": ["h"],
            "description": ["d"],
            "index_a": [[0]],
            "index_b": [[1, 2]],
            "index_x": [[0]],
        }
    )
    with pytest.raises(PrecomputedCellsError, match="at least 2 rows in 'index_a'"):
        verify_precomputed_cells(bad, num_items=3, is_symmetric=True)
    # A single A is perfectly fine when A and X are different sets.
    verify_precomputed_cells(bad.with_columns(index_x=pl.lit([1], dtype=pl.List(pl.Int64))), 3, is_symmetric=False)


def test_verify_score_levels_columns_missing() -> None:
    with pytest.raises(InvalidLevelsError, match="columns"):
        verify_score_levels(["x"], [("z",)])


def test_verify_cell_ndim() -> None:
    bad = torch.zeros(2, 3)  # 2D
    sa = torch.tensor([1, 1])
    with pytest.raises(InvalidCellError, match="3 dimensions"):
        verify_cell((bad, sa), (bad, sa), (bad, sa))


def test_verify_cell_feature_dim() -> None:
    a = torch.zeros(2, 1, 3)
    b = torch.zeros(2, 1, 4)
    s = torch.tensor([1, 1])
    with pytest.raises(InvalidCellError, match="feature dimension"):
        verify_cell((a, s), (b, s), (a, s))


def test_verify_cell_size() -> None:
    a = torch.zeros(2, 1, 3)
    bad_sizes = torch.tensor([1])
    s = torch.tensor([1, 1])
    with pytest.raises(InvalidCellError, match="size"):
        verify_cell((a, bad_sizes), (a, s), (a, s))


def test_ndim_constant() -> None:
    assert NDIM == 3


def test_verify_task_conditions_checks_types_before_duplicates() -> None:
    """An unhashable condition raises InputTypeError, not the TypeError of building the set."""
    with pytest.raises(InputTypeError):
        verify_task_conditions([["a"], "b"])  # ty: ignore[invalid-argument-type]


def test_verify_conditions_exist_accepts_known_columns() -> None:
    verify_conditions_exist(["phone", "speaker"], ["phone", "speaker"])


def test_verify_conditions_exist_unknown_raises() -> None:
    # 'phoneme' is spelled correctly and is simply the wrong name: the column is 'phone'.
    with pytest.raises(UnknownConditionError, match="phoneme"):
        verify_conditions_exist(["phone", "speaker"], ["phoneme"])


def test_unknown_condition_error_lists_available_columns() -> None:
    with pytest.raises(UnknownConditionError, match="speaker"):
        verify_conditions_exist(["phone", "speaker"], ["phone", "spk"])


# ``NoAcrossError`` guards ``cells_on_by_across`` against an empty ``across``, which ``Task`` never does:
# it is unreachable through the public API, so it stays out of the top-level namespace.
INTERNAL_EXCEPTIONS = {"NoAcrossError"}


def test_every_exception_is_exported() -> None:
    """Adding a user-facing exception without exporting it must fail here."""
    import importlib
    import inspect
    import pkgutil

    import fastabx

    defined = set()
    for module_info in pkgutil.iter_modules(fastabx.__path__):
        module = importlib.import_module(f"fastabx.{module_info.name}")
        for name, obj in vars(module).items():
            if inspect.isclass(obj) and issubclass(obj, Exception) and obj.__module__.startswith("fastabx"):
                defined.add(name)
    assert defined, "no exception class found in fastabx"
    missing = sorted(defined - set(fastabx.__all__) - INTERNAL_EXCEPTIONS)
    assert not missing, f"exceptions raised by the public API but not exported: {missing}"


def test_exported_exceptions_keep_standard_bases() -> None:
    """The exported exceptions are catchable as plain ValueError / TypeError, with no fastabx base class."""
    import fastabx

    exported = [getattr(fastabx, name) for name in fastabx.__all__ if name.endswith("Error")]
    assert len(exported) == 32
    assert all(issubclass(exc, Exception) for exc in exported)
    assert issubclass(fastabx.FeaturesSizeError, ValueError)
    assert issubclass(fastabx.FrequencyTypeError, TypeError)
