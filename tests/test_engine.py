"""Equivalence and invariance tests for the whole scoring engine (``fastabx.engine``)."""

import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
import torch
from torch.testing import assert_close
from torchdtw import dtw_batch

from fastabx import Batch, Dataset, InMemoryAccessor, Subsampler, Task
from fastabx.accessor import ArrayLike
from fastabx.constraints import constraints_all_different
from fastabx.distance import DistanceName, IdenticalDistanceDimensionError, abx_on_cell, distance_function
from fastabx.engine.distances import gathered_distances, matrix_distances, score_small_groups
from fastabx.engine.plan import find_groups, share_groups, split_groups
from fastabx.limits import Limits, Strategy
from fastabx.score import score_task
from fastabx.verify import NaNDistanceError
from tests.engines import (
    ENGINES,
    ONE_BY_ONE,
    angular_dataset,
    dataset_for_distance,
    mixed_lengths_dataset,
    sequence_dataset,
    use_engine,
)

POOLED_DISTANCES: list[DistanceName] = ["euclidean", "cosine", "kl_symmetric", "identical"]


@pytest.fixture(params=ENGINES)
def engine(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Score every group in the same way."""
    use_engine(monkeypatch, request.param)
    return request.param


@pytest.mark.usefixtures("engine")
@pytest.mark.parametrize("distance", POOLED_DISTANCES)
@pytest.mark.parametrize("with_across", [False, True])
def test_score_task_matches_abx_on_cell(distance: DistanceName, *, with_across: bool) -> None:
    dataset = dataset_for_distance(distance, with_across=True)
    by = ["context"]
    across = ["speaker"] if with_across else []
    task = Task(dataset, on="phone", by=by, across=across)
    grouped_scores, grouped_sizes = score_task(task, distance_function(distance), alignment=dtw_batch)
    for i, cell in enumerate(task):
        per_cell = float(abx_on_cell(cell, distance))
        # Plan's central claim: "grouped == per-cell, bit-for-bit".
        assert grouped_scores[i] == per_cell
        assert grouped_sizes[i] == len(cell)


@pytest.mark.usefixtures("engine")
def test_max_score_chunk_rows_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forcing tiny score-chunk rows must not change the output of score_task."""
    dataset = dataset_for_distance("euclidean")
    task = Task(dataset, on="phone", by=["context"], across=["speaker"])
    baseline_scores, baseline_sizes = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    monkeypatch.setenv("FASTABX_MAX_SCORE_CHUNK_ROWS", "4")
    chunked_scores, chunked_sizes = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    assert baseline_scores == chunked_scores
    assert baseline_sizes == chunked_sizes


@pytest.mark.usefixtures("engine")
def test_gather_chunk_rows_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = dataset_for_distance("euclidean")
    task = Task(dataset, on="phone", by=["context"], across=["speaker"])
    baseline_scores, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    monkeypatch.setenv("FASTABX_GATHER_CHUNK_ROWS", "4")
    chunked_scores, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    assert baseline_scores == chunked_scores


def test_reduction_flush_cols_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Strategy, "max_pairs_in_small_group", ONE_BY_ONE)
    dataset = dataset_for_distance("euclidean")
    task = Task(dataset, on="phone", by=["context"], across=["speaker"])
    baseline_scores, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    monkeypatch.setenv("FASTABX_REDUCTION_FLUSH_COLS", "2")
    flushed_scores, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    for a, b in zip(baseline_scores, flushed_scores, strict=True):
        assert_close(a, b, atol=1e-6, rtol=0)


def test_constrained_score_none_for_unsatisfiable_cells() -> None:
    """A constraint that filters out all triplets must produce ``None`` scores & sizes."""
    rng = np.random.default_rng(7)
    features = rng.standard_normal((12, 4)).astype(np.float32)
    labels = {
        "phone": ["a", "b"] * 6,
        "context": ["c1"] * 12,  # only one context — constraint context_a != context_b is impossible
    }
    dataset = Dataset.from_numpy(features, labels)
    task = Task(dataset, on="phone")
    scores, sizes = score_task(
        task,
        distance_function("euclidean"),
        alignment=dtw_batch,
        constraints=constraints_all_different("context"),
    )
    assert all(s is None for s in scores)
    assert all(sz is None for sz in sizes)


def test_constrained_score_sizes_equal_mask_sums() -> None:
    """Each constrained ``size`` must equal the number of True entries in the per-cell mask."""
    from fastabx.constraints import apply_constraints

    rng = np.random.default_rng(3)
    n = 18
    features = rng.standard_normal((n, 4)).astype(np.float32)
    labels = {
        "phone": ["a", "b", "c"] * 6,
        "speaker": (["s1"] * 6 + ["s2"] * 6 + ["s3"] * 6),
        "context": ["c1", "c2"] * 9,
    }
    dataset = Dataset.from_numpy(features, labels)
    task = Task(dataset, on="phone", across=["speaker"])
    cstrs = list(constraints_all_different("context"))
    _, sizes = score_task(task, distance_function("euclidean"), alignment=dtw_batch, constraints=cstrs)

    # Build the expected sizes from the mask directly.
    masked = apply_constraints(task.cells, dataset.labels, cstrs, is_symmetric=False)
    expected_sizes = [sum(v) if any(v) else None for v in masked["is_valid"].to_list()]
    assert sizes == expected_sizes


def test_empty_task_yields_nothing() -> None:
    """A task whose cells DataFrame is empty must produce no groups (hits the empty-loop branches).

    ``Task`` now rejects an empty cells DataFrame up front (``EmptyTaskError``), so this branch is
    defensive and no longer reachable through the public constructors. The task is therefore assembled
    the same way ``Task.from_cells`` does, bypassing that check, to keep the branch covered.
    """
    rng = np.random.default_rng(0)
    features = rng.standard_normal((3, 4)).astype(np.float32)
    dataset = Dataset.from_numpy(features, {"phone": ["a", "b", "c"]})
    cells = pl.DataFrame(
        schema={
            "phone": pl.String,
            "phone_b": pl.String,
            "index_a": pl.List(pl.Int64),
            "index_b": pl.List(pl.Int64),
            "index_x": pl.List(pl.Int64),
        }
    )
    task = Task.__new__(Task)
    task._set_parts(  # ruff: ignore[private-member-access]
        dataset,
        cells,
        on="phone",
        by=[],
        across=[],
        is_symmetric=True,
        header=pl.lit(None),
        description=pl.lit(None),
        subsampler_description="",
    )
    assert len(task) == 0
    distance = distance_function("euclidean")
    small, others = split_groups(task, distance)
    clusters, single = share_groups(task, others)
    assert list(score_small_groups(task, small, distance, alignment=dtw_batch)) == []
    assert list(matrix_distances(task, clusters, distance, alignment=dtw_batch)) == []
    assert list(gathered_distances(task, single, distance, alignment=dtw_batch)) == []
    assert score_task(task, distance, alignment=dtw_batch) == ([], [])


def test_env_var_chunking_invariance_via_subprocess(tmp_path: Path) -> None:
    """End-to-end check that the FASTABX_* chunk env vars don't change the final score."""
    script = tmp_path / "run.py"
    script.write_text(
        "import numpy as np, json, sys\n"
        "from fastabx import Dataset, Task, Score\n"
        "rng = np.random.default_rng(0)\n"
        "features = rng.standard_normal((24, 4)).astype('float32')\n"
        "labels = {'phone': ['a','b','c']*8, 'speaker': ['s1']*12 + ['s2']*12, 'context': ['c1','c2']*12}\n"
        "ds = Dataset.from_numpy(features, labels)\n"
        "task = Task(ds, on='phone', by=['context'], across=['speaker'])\n"
        "score = Score(task, 'euclidean')\n"
        "print(json.dumps(sorted(s for s in score.cells['score'].to_list() if s is not None)))\n"
    )
    env_base = {**os.environ, "TQDM_DISABLE": "1"}
    baseline = subprocess.check_output([sys.executable, str(script)], env=env_base, text=True)
    env_tiny = {
        **env_base,
        "FASTABX_MAX_SCORE_CHUNK_ROWS": "2",
        "FASTABX_GATHER_CHUNK_ROWS": "2",
        "FASTABX_REDUCTION_FLUSH_COLS": "2",
    }
    chunked = subprocess.check_output([sys.executable, str(script)], env=env_tiny, text=True)
    # The chunk env vars must be a no-op on the output, exactly.
    assert json.loads(baseline) == json.loads(chunked)


@pytest.mark.usefixtures("engine")
@pytest.mark.parametrize("distance", ["euclidean", "angular", "kl_symmetric"])
def test_symmetric_groups_with_dtw_match_abx_on_cell(distance: DistanceName, device: torch.device) -> None:
    """Within-condition groups of variable-length sequences, aligned with DTW, match the per-cell scores exactly."""
    task = Task(sequence_dataset(distance, device), on="phone", by=["context"])
    scores, _ = score_task(task, distance_function(distance), alignment=dtw_batch)
    assert scores == [float(abx_on_cell(cell, distance)) for cell in task]


@pytest.mark.usefixtures("engine")
@pytest.mark.parametrize("null", [False, True])
@pytest.mark.parametrize("scale", [1e-30, 1e-6, 1e6, 1e30])
@pytest.mark.parametrize("across", [False, True])
def test_angular_scores_do_not_depend_on_the_norms(
    device: torch.device, scale: float, *, null: bool, across: bool
) -> None:
    """Every engine normalizes the frames, whatever their norms, and gives the scores of the frames of norm 1."""
    speaker = ["speaker"] if across else []
    task = Task(angular_dataset(device, null=null, scale=scale), on="phone", by=["context"], across=speaker)
    scores, _ = score_task(task, distance_function("angular"), alignment=dtw_batch)
    reference = Task(
        angular_dataset(device, null=null, dtype=torch.float64), on="phone", by=["context"], across=speaker
    )
    assert scores == pytest.approx([float(abx_on_cell(cell, "angular")) for cell in reference], abs=1e-12)


def _scores_with(
    monkeypatch: pytest.MonkeyPatch, task: Task, constraints: list[pl.Expr] | None, env: dict[str, str], table: int
) -> tuple[list[float | None], list[int | None]]:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(Limits, "max_constraint_table", table)
    try:
        return score_task(task, distance_function("euclidean"), alignment=dtw_batch, constraints=constraints)
    finally:
        for name in env:
            monkeypatch.delenv(name)


@pytest.mark.usefixtures("engine")
@pytest.mark.parametrize("fixture", ["seq_dataset", "tiny_dataset"])
@pytest.mark.parametrize("across", [False, True])
@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize(
    ("env", "table"),
    [
        ({"FASTABX_GATHER_CHUNK_ROWS": "1"}, 2**22),  # Every group is oversized, so its targets are gathered lazily.
        ({"FASTABX_GATHER_CHUNK_ROWS": "9"}, 2**22),  # A mix of batched and lazy gathers.
        ({"FASTABX_GATHER_CHUNK_ROWS": "40"}, 2**22),  # Several groups per batched gather.
        ({"FASTABX_MAX_LATTICE_ELEMENTS": "1"}, 2**22),  # One (x, target) pair per call: both sides are split.
        ({"FASTABX_MAX_LATTICE_ELEMENTS": "40", "FASTABX_MAX_SCORE_CHUNK_ROWS": "3"}, 2**22),
        ({}, 1),  # Too many label combinations for a table: each block evaluates its own.
    ],
)
def test_scoring_is_invariant_to_memory_bounds(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    fixture: str,
    env: dict[str, str],
    table: int,
    *,
    across: bool,
    constrained: bool,
) -> None:
    """Splitting the gathers, the frame lattices and the constraint evaluation never changes a score or a size."""
    dataset: Dataset = request.getfixturevalue(fixture)
    task = Task(dataset, on="phone", across=["speaker"] if across else None)
    constraints = [pl.col("context_x") != pl.col("context_b")] if constrained else None
    expected = _scores_with(monkeypatch, task, constraints, {}, 2**22)
    assert _scores_with(monkeypatch, task, constraints, env, table) == expected
    if constrained:
        assert any(size is not None and size > 0 for size in expected[1])


@pytest.mark.usefixtures("engine")
def test_groups_of_different_lengths_gathered_together_match_per_cell(device: torch.device) -> None:
    """A shorter group sliced out of a longer batched gather is trimmed to its own length, without changing it."""
    rng = np.random.default_rng(4)
    phones, speakers, pieces, indices, cursor = [], [], [], {}, 0
    for i in range(16):
        speaker = "s1" if i < 8 else "s2"
        length = 2 if speaker == "s1" else 5
        phones.append("ab"[i % 2])
        speakers.append(speaker)
        pieces.append(rng.standard_normal((length, 3)).astype(np.float32))
        indices[i] = (cursor, cursor + length)
        cursor += length
    accessor = InMemoryAccessor(indices, torch.from_numpy(np.concatenate(pieces)), device)
    task = Task(Dataset(pl.DataFrame({"phone": phones, "speaker": speakers}), accessor), on="phone", by=["speaker"])
    scores, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    assert scores == [float(abx_on_cell(cell, "euclidean")) for cell in task]


@pytest.mark.parametrize("share", ["none", "half", "all"])
@pytest.mark.parametrize("pairs_chunk", [1, 50, 2**20])
@pytest.mark.parametrize("across", [False, True])
def test_scores_do_not_depend_on_how_groups_are_split(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, share: str, pairs_chunk: int, *, across: bool
) -> None:
    """Large and small groups are written at the right positions, whatever their mix and the number of chunks."""
    monkeypatch.setattr(Limits, "pairs_chunk", pairs_chunk)
    # Drop some items, so that the groups have different sizes.
    dataset = sequence_dataset("euclidean", device)
    keep = [i for i in range(48) if i % 7 and i not in {0, 6, 12, 18}]
    assert isinstance(dataset.accessor, InMemoryAccessor)
    indices = {new: dataset.accessor.indices[old] for new, old in enumerate(keep)}
    dataset = Dataset(dataset.labels[keep], InMemoryAccessor(indices, dataset.accessor.data, device))
    task = Task(dataset, on="phone", by=["context"], across=["speaker"] if across else None)
    max_pairs = {"none": 0, "half": find_groups(task.cells)["pairs"].median(), "all": 2**60}[share]
    monkeypatch.setattr(Strategy, "max_pairs_in_small_group", {device.type: max_pairs})
    small, large = split_groups(task, distance_function("euclidean"))
    assert (len(small) > 0) == (share != "none")
    assert (len(large) > 0) == (share != "all")
    scores, sizes = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    assert scores == [float(abx_on_cell(cell, "euclidean")) for cell in task]
    assert sizes == [len(cell) for cell in task]


def test_ties_and_infinite_distances_are_counted_like_one_by_one(
    monkeypatch: pytest.MonkeyPatch, device: torch.device
) -> None:
    """Many equal distances, and an infinite one tied with the excluded diagonal, get the same count."""
    values = [0.0, 0.0, 1.0, 1.0, 1e30, 0.0, 1.0, -1.0, 1e30, 2.0]
    phones = ["a"] * 5 + ["b"] * 5
    features = np.array(values, dtype=np.float32)[:, None]
    task = Task(Dataset.from_numpy(features, {"phone": phones}, device=device), on="phone")
    results = []
    for engine in ENGINES:
        with monkeypatch.context() as patch:
            use_engine(patch, engine)
            results.append(score_task(task, distance_function("euclidean"), alignment=dtw_batch))
    assert all(result == results[0] for result in results)
    assert results[0][0] == [float(abx_on_cell(cell, "euclidean")) for cell in task]


@pytest.mark.usefixtures("engine")
@pytest.mark.parametrize("across", [False, True])
@pytest.mark.parametrize("far", [0.0, 0.3, 1.0])
def test_infinite_distances_never_count_the_pair_of_x_with_itself(
    device: torch.device, far: float, *, across: bool
) -> None:
    """Infinite distances are tied with each other, and not with the pair of X with itself, which is not a triplet."""
    rng = np.random.default_rng(0)
    values = np.where(rng.random(40) < far, 1e30 * np.arange(1, 41), rng.integers(0, 4, 40)).astype(np.float32)
    labels = {"phone": ["a", "b"] * 20, "speaker": ["s1"] * 20 + ["s2"] * 20}
    dataset = Dataset.from_numpy(values[:, None], labels, device=device)
    task = Task(dataset, on="phone", across=["speaker"]) if across else Task(dataset, on="phone", by=["speaker"])
    # The squared differences overflow in float32.
    distances = torch.cdist(*[torch.from_numpy(values[:, None])] * 2, compute_mode="donot_use_mm_for_euclid_dist")
    assert distances.isinf().any() == (far > 0)
    expected = []
    for index_a, index_b, index_x in task.cells[["index_a", "index_b", "index_x"]].iter_rows():
        pairs = [(distances[x, a], distances[x, b]) for x in index_x for a in index_a for b in index_b if x != a]
        expected.append(1 - sum(1.0 if xa < xb else 0.5 * float(xa == xb) for xa, xb in pairs) / len(pairs))
    euclidean = distance_function("euclidean")
    assert score_task(task, euclidean, alignment=dtw_batch)[0] == pytest.approx(expected, abs=1e-12)
    assert [float(abx_on_cell(cell, euclidean)) for cell in task] == pytest.approx(expected, abs=1e-12)
    always_valid = [pl.col("phone_a") != pl.col("phone_b")]
    constrained, _ = score_task(task, euclidean, alignment=dtw_batch, constraints=always_valid)
    assert constrained == pytest.approx(expected, abs=1e-12)


@pytest.mark.usefixtures("engine")
def test_custom_alignment_gets_valid_lattices_and_keeps_its_precision(device: torch.device) -> None:
    """The alignment sees lengths that match its lattice, and differences below float32 precision still count."""

    def alignment(cost: torch.Tensor, sx: torch.Tensor, sy: torch.Tensor, *, symmetric: bool) -> torch.Tensor:
        assert cost.shape[:2] == (len(sx), len(sy))
        assert int(sx.max()) <= cost.size(2)
        assert int(sy.max()) <= cost.size(3)
        return 1 + dtw_batch(cost, sx, sy, symmetric=symmetric).double() * 1e-9

    task = Task(sequence_dataset("euclidean", device), on="phone", by=["context"], across=["speaker"])
    scores, _ = score_task(task, distance_function("euclidean"), alignment=alignment)
    expected, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    assert scores == expected


@pytest.mark.usefixtures("engine")
def test_nan_distance_is_rejected(device: torch.device) -> None:
    features = np.array([[0.5, 0.5], [0.2, 0.8], [-3.0, 4.0], [0.1, 0.9]], dtype=np.float32)
    task = Task(Dataset.from_numpy(features, {"phone": ["a", "a", "b", "b"]}, device=device), on="phone")
    with pytest.raises(NaNDistanceError):
        score_task(task, distance_function("kl_symmetric"), alignment=dtw_batch)


@pytest.mark.usefixtures("engine")
def test_identical_distance_rejects_several_dimensions(device: torch.device) -> None:
    dataset = Dataset.from_numpy(np.zeros((4, 2), dtype=np.float32), {"phone": ["a", "a", "b", "b"]}, device=device)
    with pytest.raises(IdenticalDistanceDimensionError):
        score_task(Task(dataset, on="phone"), distance_function("identical"), alignment=dtw_batch)


@pytest.mark.usefixtures("engine")
def test_scoring_only_reads_through_the_accessor_protocol(device: torch.device) -> None:
    """A custom accessor only has to implement what is in the protocol."""
    inner = sequence_dataset("euclidean", device).accessor

    class MinimalAccessor:
        def __init__(self) -> None:
            self.inner = inner
            self.device = device

        def __len__(self) -> int:
            return len(self.inner)

        def lengths(self, indices: npt.ArrayLike) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
            return self.inner.lengths(indices)

        def batched(self, indices: npt.ArrayLike) -> Batch:
            return self.inner.batched(indices)

    dataset = sequence_dataset("euclidean", device)
    expected = score_task(Task(dataset, on="phone"), distance_function("euclidean"), alignment=dtw_batch)
    custom = Dataset(dataset.labels, MinimalAccessor())
    assert score_task(Task(custom, on="phone"), distance_function("euclidean"), alignment=dtw_batch) == expected


@pytest.mark.usefixtures("engine")
@pytest.mark.parametrize("across", [False, True])
@pytest.mark.parametrize("max_frames", [1, 25, 200, 2**15])
def test_frames_read_at_once_are_bounded_without_changing_the_scores(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, max_frames: int, *, across: bool
) -> None:
    """No read is padded to more than the limit, except for a single sequence."""
    monkeypatch.setattr(Limits, "max_gathered_frames", max_frames)
    dataset = sequence_dataset("euclidean", device)
    task = Task(dataset, on="phone", by=["context"], across=["speaker"] if across else None)
    expected = [float(abx_on_cell(cell, "euclidean")) for cell in task]
    reads: list[tuple[int, int]] = []
    batched = dataset.accessor.batched

    def record(indices: ArrayLike) -> Batch:
        batch = batched(indices)
        reads.append((batch.data.size(0), batch.data.size(0) * batch.data.size(1)))
        return batch

    monkeypatch.setattr(dataset.accessor, "batched", record)
    scores, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    assert scores == expected
    assert reads
    assert all(frames <= max_frames or rows == 1 for rows, frames in reads)


TASKS = {
    "by context and speaker": (["context", "speaker"], None),
    "by speaker": (["speaker"], None),
    "by context across speaker": (["context"], ["speaker"]),
    "across speaker": (None, ["speaker"]),
    "across both": (None, ["context", "speaker"]),
    "on only": (None, None),
}


@pytest.mark.usefixtures("engine")
@pytest.mark.parametrize("conditions", TASKS.values(), ids=TASKS.keys())
@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("subsampled", [False, True])
def test_every_engine_matches_per_cell(
    device: torch.device, conditions: tuple[list[str] | None, list[str] | None], *, custom: bool, subsampled: bool
) -> None:
    """The scores do not depend on the way distances are computed, whatever the task and the distance."""
    by, across = conditions
    subsampler = Subsampler(3, 2) if subsampled else None
    task = Task(mixed_lengths_dataset(device), on="phone", by=by, across=across, subsampler=subsampler)
    distance = distance_function("euclidean")
    if custom:
        distance = partial(distance)
    scores, sizes = score_task(task, distance, alignment=dtw_batch)
    assert scores == [float(abx_on_cell(cell, "euclidean")) for cell in task]
    assert sizes == [len(cell) for cell in task]


def test_every_engine_gives_the_same_constrained_scores(monkeypatch: pytest.MonkeyPatch, device: torch.device) -> None:
    task = Task(mixed_lengths_dataset(device), on="phone", by=["context"])
    constraints = constraints_all_different("speaker")
    results = []
    for engine in ENGINES:
        with monkeypatch.context() as patch:
            use_engine(patch, engine)
            distance = distance_function("euclidean")
            results.append(score_task(task, distance, alignment=dtw_batch, constraints=constraints))
    assert all(result == results[0] for result in results)
    assert any(score is not None for score in results[0][0])


@pytest.mark.parametrize("engine_name", ["sliced", "listed"])
def test_groups_share_their_launches(monkeypatch: pytest.MonkeyPatch, device: torch.device, engine_name: str) -> None:
    """A custom distance is called once per cluster, with the same scores for the cells of a task with other labels."""
    use_engine(monkeypatch, engine_name)
    calls = []

    def custom(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        calls.append((len(x), len(y)))
        return distance_function("euclidean")(x, y)

    task = Task(mixed_lengths_dataset(device), on="phone", by=["context", "speaker"])
    scores, _ = score_task(task, custom, alignment=dtw_batch)
    assert len(calls) < 6 < len(find_groups(task.cells))
    calls.clear()
    # Without the conditions, the groups are not known to have anything in common.
    precomputed = Task.from_cells(task.dataset, task.cells, is_symmetric=True)
    assert score_task(precomputed, custom, alignment=dtw_batch)[0] == scores
    assert len(calls) == len(find_groups(task.cells))


@pytest.mark.usefixtures("engine")
def test_conditions_can_have_any_name(device: torch.device) -> None:
    """The labels of the user do not collide with the columns that describe the groups."""
    dataset = mixed_lengths_dataset(device)
    names = {"context": "cluster", "speaker": "pairs"}
    renamed = Dataset(dataset.labels.rename(names), dataset.accessor)
    expected, _ = score_task(
        Task(dataset, on="phone", by=["context"], across=["speaker"]),
        distance_function("euclidean"),
        alignment=dtw_batch,
    )
    task = Task(renamed, on="phone", by=["cluster"], across=["pairs"])
    assert score_task(task, distance_function("euclidean"), alignment=dtw_batch)[0] == expected
