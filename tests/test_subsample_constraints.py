"""Tests for ``fastabx.subsample`` and ``fastabx.constraints``."""

from collections import Counter
from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest

from fastabx import Dataset, Score, Task
from fastabx.cell import CellIndices
from fastabx.constraints import (
    InvalidConstraintsError,
    apply_constraints,
    constraints_all_different,
)
from fastabx.subsample import AcrossGroupSubsampler, BaseSubsampler, SizeSubsampler, Subsampler
from fastabx.verify import InputTypeError, InvalidSubsamplingError
from tests.reference import reference_subsample


def test_subsampler_description() -> None:
    size, across = "maximal number of A, B, or X in a cell: 10", "maximal number of X for (A, B): 5"
    assert SizeSubsampler(10).description() == size
    assert AcrossGroupSubsampler(5).description() == across
    assert Subsampler(max_size_group=10, max_x_across=5).description() == f"{across}, {size}"
    assert Subsampler(max_size_group=10, max_x_across=None).description() == size
    assert not Subsampler(max_size_group=None, max_x_across=None).description()


def test_subsampler_rejects_invalid_sizes() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        Subsampler(max_size_group=1, max_x_across=None)
    with pytest.raises(ValueError, match="at least 2"):
        Subsampler(max_size_group=10, max_x_across=0)
    for size in ("oops", 2.5, True):
        with pytest.raises(InputTypeError):
            Subsampler(max_size_group=size, max_x_across=None)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputTypeError):
        Subsampler(max_size_group=10, max_x_across=5, seed=0.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputTypeError):
        Subsampler(max_size_group=None, max_x_across=None, seed=0.5)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("subsampler", [SizeSubsampler, AcrossGroupSubsampler])
def test_single_subsamplers_reject_invalid_parameters(
    subsampler: type[SizeSubsampler] | type[AcrossGroupSubsampler],
) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        subsampler(1)
    with pytest.raises(InputTypeError):
        subsampler(None)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputTypeError):
        subsampler(5, seed=0.5)  # ty: ignore[invalid-argument-type]


def test_subsamplers_accept_numpy_integers() -> None:
    for cls in (SizeSubsampler, AcrossGroupSubsampler):
        subsampler = cls(np.int64(10), seed=np.int64(3))  # ty: ignore[invalid-argument-type]
        assert (subsampler.size, subsampler.seed) == (10, 3)
        assert type(subsampler.size) is type(subsampler.seed) is int
    Subsampler(np.int64(10), np.int32(5), seed=np.int64(3))  # ty: ignore[invalid-argument-type]


def test_constraints_all_different_builds_expressions() -> None:
    cstrs = list(constraints_all_different("speaker"))
    assert len(cstrs) == 1
    # The expression references three columns: speaker_a, speaker_x, speaker_b.
    roots = set(cstrs[0].meta.root_names())
    assert roots == {"speaker_a", "speaker_x", "speaker_b"}


def test_apply_constraints_adds_is_valid_matches_hand_computed_mask() -> None:
    rng = np.random.default_rng(0)
    features = rng.standard_normal((9, 3)).astype(np.float32)
    contexts = ["c1", "c2", "c3"] * 3
    labels = {
        "phone": ["a", "b", "c"] * 3,
        "speaker": (["s1"] * 3 + ["s2"] * 3 + ["s3"] * 3),
        "context": contexts,
    }
    dataset = Dataset.from_numpy(features, labels)
    task = Task(dataset, on="phone", across=["speaker"])
    out = apply_constraints(task.cells, dataset.labels, constraints_all_different("context"), is_symmetric=False)
    assert "is_valid" in out.columns

    # Hand-compute the expected mask per cell and compare bit-for-bit.
    for row in out.iter_rows(named=True):
        nx = len(row["index_x"])
        na = len(row["index_a"])
        nb = len(row["index_b"])
        expected = []
        for ix in row["index_x"]:
            for ia in row["index_a"]:
                for ib in row["index_b"]:
                    cx, ca, cb = contexts[ix], contexts[ia], contexts[ib]
                    expected.append(len({ca, cb, cx}) == 3)
        assert row["is_valid"] == expected
        assert len(row["is_valid"]) == nx * na * nb


def test_apply_constraints_no_matching_columns_raises() -> None:
    rng = np.random.default_rng(0)
    features = rng.standard_normal((6, 3)).astype(np.float32)
    labels = {"phone": ["a", "b", "c"] * 2, "speaker": ["s1", "s1", "s1", "s2", "s2", "s2"]}
    dataset = Dataset.from_numpy(features, labels)
    task = Task(dataset, on="phone", across=["speaker"])
    with pytest.raises(InvalidConstraintsError):
        apply_constraints(task.cells, dataset.labels, constraints_all_different("not_a_column"), is_symmetric=False)


def test_apply_constraints_handles_cells_with_identical_conditions() -> None:
    """Two distinct cells sharing the same condition columns must each get their own mask.

    Regrouping used to happen on the condition columns, which collapsed these two cells into one and
    raised rather than misaligning. They are now matched back by row number, so this works and each
    cell keeps the mask of its own triplets.
    """
    rng = np.random.default_rng(0)
    features = rng.standard_normal((6, 3)).astype(np.float32)
    labels = pl.DataFrame({"phone": ["a", "b"] * 3, "context": ["c1", "c2", "c3"] * 2})
    dataset = Dataset.from_numpy(features, labels)
    cells = pl.DataFrame(
        {
            "phone": ["a", "a"],
            "phone_b": ["b", "b"],
            "index_a": [[0, 2], [0, 4]],
            "index_b": [[1, 3], [1, 5]],
            "index_x": [[0, 2], [0, 4]],
        }
    )
    out = apply_constraints(cells, dataset.labels, constraints_all_different("context"), is_symmetric=False)
    assert len(out) == 2
    contexts = labels["context"].to_list()
    for row, (index_a, index_b, index_x) in enumerate(
        zip(cells["index_a"], cells["index_b"], cells["index_x"], strict=True)
    ):
        expected = [
            contexts[a] != contexts[x] and contexts[a] != contexts[b] and contexts[x] != contexts[b]
            for x in index_x
            for a in index_a
            for b in index_b
        ]
        assert out["is_valid"].to_list()[row] == expected


def test_apply_constraints_symmetric_adds_index_inequality() -> None:
    rng = np.random.default_rng(0)
    features = rng.standard_normal((9, 3)).astype(np.float32)
    labels = {
        "phone": ["a", "b", "c"] * 3,
        "context": ["c1", "c2", "c3"] * 3,
    }
    dataset = Dataset.from_numpy(features, labels)
    task = Task(dataset, on="phone")
    out = apply_constraints(task.cells, dataset.labels, constraints_all_different("context"), is_symmetric=True)
    assert "is_valid" in out.columns
    # In symmetric mode the diagonal (X==A) is excluded: at least one False in the flat mask.
    any_false = any(False in vals for vals in out["is_valid"].to_list())
    assert any_false


@pytest.mark.parametrize("is_symmetric", [True, False])
def test_apply_constraints_mask_order_matches_brute_force(*, is_symmetric: bool) -> None:
    """The flat mask must be in x-major, then a, then b order, element for element.

    Scoring a cell reshapes its ``is_valid`` list to ``(nx, na, nb)``, so any permutation
    inside a cell silently scrambles which triplets are kept instead of raising. The joins and the
    group-by do not preserve row order on the streaming engine, so this pins the order against an
    independent brute-force oracle rather than against a checksum, which a permutation would pass.
    """
    rng = np.random.default_rng(3)
    n = 240
    dataset = Dataset.from_numpy(
        rng.standard_normal((n, 3)).astype(np.float32),
        {
            "phone": [f"p{i % 5}" for i in range(n)],
            "ctx": [f"c{(i // 5) % 3}" for i in range(n)],
            "speaker": [f"s{(i // 2) % 4}" for i in range(n)],
        },
    )
    across = None if is_symmetric else ["speaker"]
    task = Task(dataset, on="phone", by=["ctx"], across=across)
    assert task.is_symmetric is is_symmetric
    out = apply_constraints(
        task.cells, dataset.labels, constraints_all_different("speaker"), is_symmetric=is_symmetric
    )
    speakers = dataset.labels["speaker"].to_list()
    got = out["is_valid"].to_list()
    assert len(got) == len(task)
    for flat, (index_a, index_b, index_x) in zip(
        got, task.cells[["index_a", "index_b", "index_x"]].iter_rows(), strict=True
    ):
        expected = [
            speakers[a] != speakers[x]
            and speakers[a] != speakers[b]
            and speakers[x] != speakers[b]
            and (a != x or not is_symmetric)
            for x in index_x
            for a in index_a
            for b in index_b
        ]
        assert list(flat) == expected


def _dataset_with_index_prefixed_label() -> Dataset:
    """Build a dataset whose BY condition is named ``indexer``: legal, but it starts with "index"."""
    rng = np.random.default_rng(0)
    features = rng.standard_normal((12, 4)).astype(np.float32)
    labels = {"phone": list("aabbcc") * 2, "indexer": ["g1"] * 6 + ["g2"] * 6}
    return Dataset.from_numpy(features, labels)


def test_condition_named_like_an_index_column_is_not_treated_as_one() -> None:
    """Only ``index_a``/``index_b``/``index_x`` are index columns, not everything starting with "index".

    A condition the user happened to name ``indexer`` used to be swept up by the ``starts_with("index")``
    selectors: the subsampler tried to explode it, and the collapse dropped it before averaging.
    """
    from fastabx import Score

    dataset = _dataset_with_index_prefixed_label()
    task = Task(dataset, on="phone", by=["indexer"], subsampler=Subsampler(2, None))
    assert "indexer" in task.cells.columns
    score = Score(task, "euclidean", progress=False)
    assert "indexer" in score.details(levels=[]).columns
    assert 0 <= score.collapse(levels=["indexer"]) <= 1


def _mic_dataset(mic_name: str, mics: Sequence[object]) -> Dataset:
    rng = np.random.default_rng(0)
    features = rng.standard_normal((12, 3)).astype(np.float32)
    return Dataset.from_numpy(features, {"phone": list("aaaaaabbbbbb"), mic_name: mics})


def test_constraint_on_label_ending_like_a_suffix() -> None:
    """Only one suffix is stripped: ``mic_b_a`` refers to the label ``mic_b``, not ``mic``."""
    mics = [0, 1, 2] * 4
    expected = Score(
        Task(_mic_dataset("mic", mics), on="phone"),
        "euclidean",
        progress=False,
        constraints=constraints_all_different("mic"),
    )
    actual = Score(
        Task(_mic_dataset("mic_b", mics), on="phone"),
        "euclidean",
        progress=False,
        constraints=constraints_all_different("mic_b"),
    )
    assert actual.cells["score"].to_list() == expected.cells["score"].to_list()
    assert actual.cells["size"].to_list() == expected.cells["size"].to_list()


def test_constraint_without_suffix_raises() -> None:
    dataset = _mic_dataset("mic", [0, 1, 2] * 4)
    with pytest.raises(InvalidConstraintsError, match="'mic' has no '_a', '_b' or '_x' suffix"):
        Score(Task(dataset, on="phone"), "euclidean", progress=False, constraints=[pl.col("mic") != pl.col("mic_x")])


def test_constraint_on_unknown_label_names_it() -> None:
    dataset = _mic_dataset("mic", [0, 1, 2] * 4)
    with pytest.raises(InvalidConstraintsError, match="'room'"):
        Score(Task(dataset, on="phone"), "euclidean", progress=False, constraints=constraints_all_different("room"))


def test_constraint_evaluating_to_null_invalidates_the_triplet() -> None:
    """A null label in a constrained column makes the constraint null, and so the triplet invalid."""
    mics = [0, 1, 2] * 4
    reference = Score(
        Task(_mic_dataset("mic", mics), on="phone"),
        "euclidean",
        progress=False,
        constraints=constraints_all_different("mic"),
    )
    with_nulls = Score(
        Task(_mic_dataset("mic", [None if m == 2 else m for m in mics]), on="phone"),
        "euclidean",
        progress=False,
        constraints=constraints_all_different("mic"),
    )
    # With mic 2 missing, only (A, B, X) all from mics 0, 1 and 2 were valid: none remains.
    assert (reference.cells["size"] > 0).all()
    assert with_nulls.cells["score"].null_count() == len(with_nulls.cells)


def test_empty_constraints_raise() -> None:
    dataset = _mic_dataset("mic", [0, 1, 2] * 4)
    with pytest.raises(InvalidConstraintsError, match="No valid column"):
        Score(Task(dataset, on="phone"), "euclidean", progress=False, constraints=[])


def _subsampling_dataset() -> Dataset:
    """Labels with a few datapoints per cell, where joining the phones with a hyphen gives the same text twice."""
    rng = np.random.default_rng(0)
    n = 300
    labels = {
        "phone": rng.choice(["a-b", "c", "a", "b-c"], n).tolist(),
        "context": rng.choice(["c1", "c2"], n).tolist(),
        "speaker": rng.choice(["s1", "s2", "s3", "s4"], n).tolist(),
        "session": rng.choice(["x", "y"], n).tolist(),
    }
    return Dataset.from_numpy(np.zeros((n, 1), dtype=np.float32), labels)


ACROSS = pytest.mark.parametrize("across", [[], ["speaker"], ["speaker", "session"]])


@ACROSS
@pytest.mark.parametrize("seed", [0, 3])
@pytest.mark.parametrize(
    ("max_size_group", "max_x_across"), [(2, None), (None, 2), (3, 2), (10, 5), (None, None), (100, 100)]
)
def test_task_subsamples_like_the_reference(
    across: list[str], max_size_group: int | None, max_x_across: int | None, seed: int
) -> None:
    """The same cells are kept, in the same order and with the same datapoints."""
    dataset = _subsampling_dataset()
    complete = Task(dataset, on="phone", by=["context"], across=across).cells
    expected = reference_subsample(complete, max_size_group, max_x_across if across else None, seed)
    subsampler = Subsampler(max_size_group, max_x_across, seed)
    cells = Task(dataset, on="phone", by=["context"], across=across, subsampler=subsampler).cells
    assert cells.equals(expected)
    assert cells.schema == expected.schema


@ACROSS
def test_subsampled_cells_are_taken_from_the_complete_ones(across: list[str]) -> None:
    dataset = _subsampling_dataset()
    conditions = ["phone", "phone_b", "context", *across, *(f"{name}_x" for name in across)]
    complete = Task(dataset, on="phone", by=["context"], across=across).cells.rows_by_key(conditions, named=True)
    cells = Task(dataset, on="phone", by=["context"], across=across, subsampler=Subsampler(4, 2)).cells
    for row in cells.iter_rows(named=True):
        (before,) = complete[tuple(row[name] for name in conditions)]
        for column in ("index_a", "index_b", "index_x"):
            assert len(row[column]) == min(4, len(before[column]))
            assert set(row[column]) <= set(before[column])
        assert across or row["index_a"] == row["index_x"]
    num_x = Counter(
        key[: 3 + len(across)] for key in complete
    )  # Without across conditions, a single X for each (A, B)
    assert len(cells) == sum(min(2, count) for count in num_x.values())


def test_subsampling_depends_on_the_seed() -> None:
    dataset = _subsampling_dataset()
    first, second = (
        Task(dataset, on="phone", across=["speaker"], subsampler=Subsampler(4, 2, seed)).cells for seed in (0, 1)
    )
    assert first["speaker_x"].to_list() != second["speaker_x"].to_list()
    assert first["index_a"].to_list() != second["index_a"].to_list()


@ACROSS
def test_subsampler_chains_the_two_others(across: list[str]) -> None:
    dataset = _subsampling_dataset()
    both, chained, reverse = (
        Task(dataset, on="phone", by=["context"], across=across, subsampler=subsampler).cells
        for subsampler in (
            Subsampler(3, 2, seed=1),
            AcrossGroupSubsampler(2, seed=1) + SizeSubsampler(3, seed=1),
            SizeSubsampler(3, seed=1) + AcrossGroupSubsampler(2, seed=1),
        )
    )
    assert both.equals(chained)
    assert both.equals(reverse)


class FirstCells(BaseSubsampler):
    """An extension that only changes the cells."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __call__(self, indices: CellIndices) -> CellIndices:
        return CellIndices(indices.cells.head(self.size), indices.groups)


class FirstItems(BaseSubsampler):
    """An extension that only changes the groups of datapoints."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __call__(self, indices: CellIndices) -> CellIndices:
        return CellIndices(indices.cells, indices.groups.with_columns(pl.col("index").list.head(self.size)))


class FirstItemsOfX(BaseSubsampler):
    """An extension that changes both, to give X its own version of the groups."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __call__(self, indices: CellIndices) -> CellIndices:
        num_groups = indices.groups.select(pl.len()).collect().item()
        of_x = indices.groups.select(pl.col("group") + num_groups, pl.col("index").list.head(self.size))
        cells = indices.cells.with_columns(pl.col("group_x") + num_groups)
        return CellIndices(cells, pl.concat([indices.groups, of_x]))


@ACROSS
def test_custom_subsamplers_are_chained_with_the_others(across: list[str]) -> None:
    dataset = _subsampling_dataset()
    custom, builtin = (
        Task(dataset, on="phone", by=["context"], across=across, subsampler=subsampler)
        for subsampler in (Subsampler(None, 2) + FirstCells(7) + FirstItems(3), AcrossGroupSubsampler(2))
    )
    index = pl.col("index_a", "index_b", "index_x")
    assert custom.cells.equals(builtin.cells.head(7).with_columns(index.list.head(3)))
    assert "FirstCells, FirstItems" in repr(custom)


def test_custom_subsampler_can_treat_x_differently() -> None:
    dataset = _subsampling_dataset()
    complete = Task(dataset, on="phone", across=["speaker"]).cells
    cells = Task(dataset, on="phone", across=["speaker"], subsampler=FirstItemsOfX(1)).cells
    assert cells.equals(complete.with_columns(pl.col("index_x").list.head(1)))
    with pytest.raises(InvalidSubsamplingError, match="same set"):
        Task(dataset, on="phone", subsampler=FirstItemsOfX(4))


def test_subsampling_must_leave_enough_datapoints() -> None:
    """Without across conditions, a single A has no triplet left once the diagonal is dropped."""
    dataset = _subsampling_dataset()
    assert len(Task(dataset, on="phone", across=["speaker"], subsampler=FirstItems(1))) > 0
    with pytest.raises(InvalidSubsamplingError, match="less than 2 datapoints in 'index_a'"):
        Task(dataset, on="phone", subsampler=FirstItems(1))
    with pytest.raises(InvalidSubsamplingError, match="less than 1 datapoints in 'index_a'"):
        Task(dataset, on="phone", across=["speaker"], subsampler=FirstItems(0))


def test_subsampling_must_keep_the_groups_of_its_cells() -> None:
    class FirstGroup(BaseSubsampler):
        def __call__(self, indices: CellIndices) -> CellIndices:
            return CellIndices(indices.cells, indices.groups.head(1))

    with pytest.raises(InvalidSubsamplingError, match="datapoints in 'index_a'"):
        Task(_subsampling_dataset(), on="phone", subsampler=FirstGroup())


def test_group_numbers_must_be_unique() -> None:
    """Otherwise each cell would silently be there several times."""

    class Twice(BaseSubsampler):
        def __call__(self, indices: CellIndices) -> CellIndices:
            return CellIndices(indices.cells, pl.concat([indices.groups, indices.groups]))

    with pytest.raises(pl.exceptions.ComputeError, match="m:1"):
        Task(_subsampling_dataset(), on="phone", subsampler=Twice())
