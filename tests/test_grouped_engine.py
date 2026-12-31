"""Equivalence and invariance tests for the grouped scoring engine (``fastabx.engine``)."""

import json
import os
import subprocess
import sys
from functools import partial
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from torch.testing import assert_close
from torchdtw import dtw_batch

from fastabx import Batch, Dataset, InMemoryAccessor, Subsampler, Task
from fastabx.accessor import ArrayLike
from fastabx.constraints import constraints_all_different
from fastabx.distance import DistanceName, IdenticalDistanceDimensionError, abx_on_cell, distance_function
from fastabx.engine.count import GroupDistances, GroupReducer, grouped_contributions, masked_contributions
from fastabx.engine.distances import (
    InverseNorms,
    distances_between,
    gathered_distances,
    matrix_distances,
    score_small_groups,
)
from fastabx.engine.plan import (
    count_unique,
    find_groups,
    length_blocks,
    matrix_blocks,
    pair_blocks,
    share_groups,
    split_groups,
)
from fastabx.limits import Limits, Strategy
from fastabx.score import score_task
from fastabx.verify import NaNDistanceError

POOLED_DISTANCES: list[DistanceName] = ["euclidean", "cosine", "kl_symmetric", "identical"]


ONE_BY_ONE = {"cpu": 0, "cuda": 0}
MANY_AT_A_TIME = {"cpu": 2**60, "cuda": 2**60}


ENGINES = ["gathered", "blocks", "sliced", "listed", "many"]


def use_engine(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Choose how the groups are scored, whatever would be the fastest.

    ``gathered``: one by one, read together. ``blocks``: one by one, each read by blocks of similar lengths. ``sliced``
    and ``listed``: from a matrix shared by several groups, that are counted one by one or together. ``many``: from a
    list of pairs, for the unconstrained groups with a built-in distance.
    """
    monkeypatch.setattr(Strategy, "max_pairs_in_small_group", MANY_AT_A_TIME if name == "many" else ONE_BY_ONE)
    monkeypatch.setattr(Strategy, "max_pairs_counted_together", MANY_AT_A_TIME if name == "listed" else ONE_BY_ONE)
    launch = 0 if name == "blocks" else 2**40  # A free launch is never worth sharing, a costly one always is.
    monkeypatch.setattr(Strategy, "launch_cost", {"cpu": launch, "cuda": launch})
    monkeypatch.setattr(Strategy, "launches_per_cluster", 1)
    monkeypatch.setattr(Strategy, "max_waste", 2**20)
    if name == "gathered":
        monkeypatch.setattr("fastabx.engine.plan.condition_columns", lambda _: [])


@pytest.fixture(params=ENGINES)
def engine(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Score every group in the same way."""
    use_engine(monkeypatch, request.param)
    return request.param


def _normalize_for_distance(features: np.ndarray, distance: DistanceName) -> np.ndarray:
    if distance == "kl_symmetric":
        f = np.abs(features) + 0.1
        return (f / f.sum(1, keepdims=True)).astype(np.float32)
    if distance == "identical":
        return (np.arange(features.shape[0]) % 3).reshape(-1, 1).astype(np.float32)
    return features.astype(np.float32)


def _dataset_for_distance(distance: DistanceName, *, with_across: bool = True) -> Dataset:
    rng = np.random.default_rng(123)
    n, d = 36, 5
    features = rng.standard_normal((n, d)).astype(np.float32)
    features = _normalize_for_distance(features, distance)
    phones: list[object] = ["a", "b", "c"] * 12
    speakers: list[object] = (["s1"] * 12) + (["s2"] * 12) + (["s3"] * 12)
    contexts: list[object] = ["c1", "c2"] * 18
    labels: dict[str, list[object]] = {"phone": phones, "speaker": speakers, "context": contexts}
    if not with_across:
        labels.pop("speaker")
    return Dataset.from_numpy(features, labels)


@pytest.mark.usefixtures("engine")
@pytest.mark.parametrize("distance", POOLED_DISTANCES)
@pytest.mark.parametrize("with_across", [False, True])
def test_score_task_matches_abx_on_cell(distance: DistanceName, *, with_across: bool) -> None:
    dataset = _dataset_for_distance(distance, with_across=True)
    by = ["context"]
    across = ["speaker"] if with_across else []
    task = Task(dataset, on="phone", by=by, across=across)
    grouped_scores, grouped_sizes = score_task(task, distance_function(distance), alignment=dtw_batch)
    for i, cell in enumerate(task):
        per_cell = float(abx_on_cell(cell, distance))
        # Plan's central claim: "grouped == per-cell, bit-for-bit".
        assert grouped_scores[i] == per_cell
        assert grouped_sizes[i] == len(cell)


def test_grouped_contributions_unmasked_vs_all_true_mask() -> None:
    rng = torch.Generator().manual_seed(0)
    nx, na, nb = 4, 5, 6
    dxa = torch.randn(nx, na, generator=rng)
    dxb = torch.randn(nx, nb, generator=rng)
    mask = torch.ones(nx, na, nb)
    unmasked = grouped_contributions(dxa, dxb)
    masked = masked_contributions(dxa, dxb, mask)[0]
    assert_close(unmasked, masked)


def test_grouped_contributions_all_zero_mask_yields_zero() -> None:
    rng = torch.Generator().manual_seed(1)
    nx, na, nb = 3, 4, 5
    dxa = torch.randn(nx, na, generator=rng)
    dxb = torch.randn(nx, nb, generator=rng)
    mask = torch.zeros(nx, na, nb)
    masked = masked_contributions(dxa, dxb, mask)[0]
    assert torch.all(masked == 0)


def test_grouped_contributions_partial_mask_matches_hand_computed() -> None:
    """With a partial mask the per-B sum must equal a loop over the True triplets."""
    keep_prob = 0.4
    rng = torch.Generator().manual_seed(2)
    nx, na, nb = 4, 3, 5
    dxa = torch.randn(nx, na, generator=rng)
    dxb = torch.randn(nx, nb, generator=rng)
    mask = (torch.rand(nx, na, nb, generator=rng) > keep_prob).to(dxa.dtype)
    got = masked_contributions(dxa, dxb, mask)[0]
    # Hand-compute: per b column, sum 0.5*(1 - sign(dxa - dxb)) * mask over (nx, na).
    expected = torch.zeros(nb)
    for ib in range(nb):
        for ix in range(nx):
            for ia in range(na):
                if mask[ix, ia, ib] > 0:
                    diff = dxa[ix, ia] - dxb[ix, ib]
                    sign = 0.0 if diff == 0 else (1.0 if diff > 0 else -1.0)
                    expected[ib] += 0.5 * (1 - sign)
    torch.testing.assert_close(got * 0.5, expected)  # Counts are doubled to stay exact integers.


@pytest.mark.usefixtures("engine")
def test_max_score_chunk_rows_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forcing tiny score-chunk rows must not change the output of score_task."""
    dataset = _dataset_for_distance("euclidean")
    task = Task(dataset, on="phone", by=["context"], across=["speaker"])
    baseline_scores, baseline_sizes = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    monkeypatch.setenv("FASTABX_MAX_SCORE_CHUNK_ROWS", "4")
    chunked_scores, chunked_sizes = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    assert baseline_scores == chunked_scores
    assert baseline_sizes == chunked_sizes


@pytest.mark.usefixtures("engine")
def test_gather_chunk_rows_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = _dataset_for_distance("euclidean")
    task = Task(dataset, on="phone", by=["context"], across=["speaker"])
    baseline_scores, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    monkeypatch.setenv("FASTABX_GATHER_CHUNK_ROWS", "4")
    chunked_scores, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    assert baseline_scores == chunked_scores


def test_reduction_flush_cols_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Strategy, "max_pairs_in_small_group", ONE_BY_ONE)
    dataset = _dataset_for_distance("euclidean")
    task = Task(dataset, on="phone", by=["context"], across=["speaker"])
    baseline_scores, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    monkeypatch.setenv("FASTABX_REDUCTION_FLUSH_COLS", "2")
    flushed_scores, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    for a, b in zip(baseline_scores, flushed_scores, strict=True):
        assert_close(a, b, atol=1e-6, rtol=0)


def test_group_reducer_finalize_flushes_remainder() -> None:
    dataset = _dataset_for_distance("euclidean")
    task = Task(dataset, on="phone", by=["context"], across=["speaker"])
    reducer = GroupReducer(len(task), is_symmetric=task.is_symmetric)
    distance = partial(distance_function("euclidean"))  # Not a built-in distance: the pairs are not listed.
    clusters, single = share_groups(task, split_groups(task, distance)[1])
    for part in chain(
        matrix_distances(task, clusters, distance, alignment=dtw_batch),
        gathered_distances(task, single, distance, alignment=dtw_batch),
    ):
        reducer.add(part)
    # Don't flush manually — finalize() must do it.
    scores, sizes = reducer.finalize()
    expected_scores, expected_sizes = score_task(task, distance, alignment=dtw_batch)
    assert scores == expected_scores
    assert sizes == expected_sizes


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
        dataset, cells, on="phone", by=[], across=[], is_symmetric=True, subsampler_description=""
    )
    assert len(task) == 0
    distance = distance_function("euclidean")
    small, others = split_groups(task, distance)
    clusters, single = share_groups(task, others)
    assert list(score_small_groups(task, small, distance, alignment=dtw_batch)) == []
    assert list(matrix_distances(task, clusters, distance, alignment=dtw_batch)) == []
    assert list(gathered_distances(task, single, distance, alignment=dtw_batch)) == []
    assert score_task(task, distance, alignment=dtw_batch) == ([], [])


def test_group_reducer_constrained_without_mask_raises() -> None:
    """A constrained reducer receiving a group with no mask must raise NoConstraintsError."""
    from fastabx.constraints import NoConstraintsError

    reducer = GroupReducer(num_cells=1, is_symmetric=False, constrained=True)
    with pytest.raises(NoConstraintsError):
        reducer.add(GroupDistances(torch.zeros(2, 3), rows=[2, 1], positions=[0]))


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


def _sequence_dataset(distance: DistanceName, device: torch.device) -> Dataset:
    """Variable-length sequences, with several items per (phone, context) so that DTW is exercised."""
    rng = np.random.default_rng(11)
    phones, speakers, contexts, pieces, indices, cursor = [], [], [], [], {}, 0
    for i in range(48):
        length = int(rng.integers(2, 7))
        phones.append("abc"[i % 3])
        speakers.append(f"s{(i // 6) % 2}")
        contexts.append(f"c{(i // 3) % 2}")
        pieces.append(_normalize_for_distance(rng.standard_normal((length, 4)), distance))
        indices[i] = (cursor, cursor + length)
        cursor += length
    labels = pl.DataFrame({"phone": phones, "speaker": speakers, "context": contexts})
    return Dataset(labels, InMemoryAccessor(indices, torch.from_numpy(np.concatenate(pieces)), device))


@pytest.mark.usefixtures("engine")
@pytest.mark.parametrize("distance", ["euclidean", "angular", "kl_symmetric"])
def test_symmetric_groups_with_dtw_match_abx_on_cell(distance: DistanceName, device: torch.device) -> None:
    """Within-condition groups of variable-length sequences, aligned with DTW, match the per-cell scores exactly."""
    task = Task(_sequence_dataset(distance, device), on="phone", by=["context"])
    scores, _ = score_task(task, distance_function(distance), alignment=dtw_batch)
    assert scores == [float(abx_on_cell(cell, distance)) for cell in task]


def _angular_dataset(
    device: torch.device, *, null: bool, scale: float = 1.0, dtype: torch.dtype = torch.float32
) -> Dataset:
    """Sequences with other norms than the ones of ``_sequence_dataset``, and possibly null frames."""
    dataset = _sequence_dataset("angular", device)
    assert isinstance(dataset.accessor, InMemoryAccessor)
    data = dataset.accessor.data.double()
    if null:
        data[::5] = 0
    data[::2] *= scale
    accessor = InMemoryAccessor(dataset.accessor.indices, data.to(dtype), device)
    return Dataset(dataset.labels, accessor)


@pytest.mark.usefixtures("engine")
@pytest.mark.parametrize("null", [False, True])
@pytest.mark.parametrize("scale", [1e-30, 1e-6, 1e6, 1e30])
@pytest.mark.parametrize("across", [False, True])
def test_angular_scores_do_not_depend_on_the_norms(
    device: torch.device, scale: float, *, null: bool, across: bool
) -> None:
    """Every engine normalizes the frames, whatever their norms, and gives the scores of the frames of norm 1."""
    speaker = ["speaker"] if across else []
    task = Task(_angular_dataset(device, null=null, scale=scale), on="phone", by=["context"], across=speaker)
    scores, _ = score_task(task, distance_function("angular"), alignment=dtw_batch)
    reference = Task(
        _angular_dataset(device, null=null, dtype=torch.float64), on="phone", by=["context"], across=speaker
    )
    assert scores == pytest.approx([float(abx_on_cell(cell, "angular")) for cell in reference], abs=1e-12)


@pytest.mark.parametrize("null", [False, True])
def test_inverse_norms(monkeypatch: pytest.MonkeyPatch, device: torch.device, *, null: bool) -> None:
    monkeypatch.setattr(Limits, "max_gathered_frames", 20)
    accessor = _angular_dataset(device, null=null, scale=100).accessor
    items = np.array([7, 3, 40, 12, 5, 21, 30])
    norms = InverseNorms.read(accessor, items)
    assert norms is not None
    assert norms.has_null == null
    batch = accessor.batched(items)
    expected = torch.nan_to_num(1 / batch.data.norm(dim=2), posinf=0)
    assert_close(norms.padded(torch.from_numpy(items).to(device), batch.data.size(1)), expected)


@pytest.mark.parametrize(("scale", "dtype"), [(1e-30, torch.float32), (1e30, torch.float32), (1, torch.float16)])
def test_no_inverse_norms_when_dot_products_are_not_safe(
    device: torch.device, scale: float, dtype: torch.dtype
) -> None:
    accessor = _angular_dataset(device, null=True, scale=scale, dtype=dtype).accessor
    assert InverseNorms.read(accessor, np.arange(len(accessor))) is None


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
    dataset = _sequence_dataset("euclidean", device)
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
def test_custom_alignment_gets_valid_lattices_and_keeps_its_precision(device: torch.device) -> None:
    """The alignment sees lengths that match its lattice, and differences below float32 precision still count."""

    def alignment(cost: torch.Tensor, sx: torch.Tensor, sy: torch.Tensor, *, symmetric: bool) -> torch.Tensor:
        assert cost.shape[:2] == (len(sx), len(sy))
        assert int(sx.max()) <= cost.size(2)
        assert int(sy.max()) <= cost.size(3)
        return 1 + dtw_batch(cost, sx, sy, symmetric=symmetric).double() * 1e-9

    task = Task(_sequence_dataset("euclidean", device), on="phone", by=["context"], across=["speaker"])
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
    """A custom accessor only has to implement ``lengths`` and ``batched``, called with what they document."""
    inner = _sequence_dataset("euclidean", device).accessor

    class MinimalAccessor:
        def __init__(self) -> None:
            self.inner = inner
            self.device = device

        def __len__(self) -> int:
            return len(self.inner)

        def lengths(self, indices: list[int]) -> np.ndarray:
            assert isinstance(indices, list)
            return self.inner.lengths(indices)

        def batched(self, indices: object) -> Batch:
            return self.inner.batched(np.asarray(indices))

    dataset = _sequence_dataset("euclidean", device)
    expected = score_task(Task(dataset, on="phone"), distance_function("euclidean"), alignment=dtw_batch)
    custom = Dataset(dataset.labels, MinimalAccessor())  # ty: ignore[invalid-argument-type]
    assert score_task(Task(custom, on="phone"), distance_function("euclidean"), alignment=dtw_batch) == expected


def test_pairs_are_not_listed_on_cpu(tiny_dataset: Dataset, device: torch.device) -> None:
    """Comparing a list of pairs is slower on CPU, especially with few threads."""
    small, large = split_groups(Task(tiny_dataset, on="phone"), distance_function("euclidean"))
    assert (len(small) == 0) == (device.type == "cpu")
    assert (len(large) == 0) == (device.type == "cuda")


def test_pairs_are_not_listed_with_a_custom_distance_or_constraints(
    monkeypatch: pytest.MonkeyPatch, tiny_dataset: Dataset
) -> None:
    monkeypatch.setattr(Strategy, "max_pairs_in_small_group", MANY_AT_A_TIME)
    task = Task(tiny_dataset, on="phone")

    def custom(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return distance_function("euclidean")(x, y)

    assert len(split_groups(task, custom)[0]) == 0
    assert len(split_groups(task, distance_function("euclidean"), constraints=[])[0]) == 0
    small, _ = split_groups(task, distance_function("euclidean"))
    assert len(small) > 0
    assert list(score_small_groups(task, small, custom, alignment=dtw_batch)) == []


@pytest.mark.usefixtures("engine")
@pytest.mark.parametrize("across", [False, True])
@pytest.mark.parametrize("max_frames", [1, 25, 200, 2**15])
def test_frames_read_at_once_are_bounded_without_changing_the_scores(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, max_frames: int, *, across: bool
) -> None:
    """No read is padded to more than the limit, except for a single sequence."""
    monkeypatch.setattr(Limits, "max_gathered_frames", max_frames)
    dataset = _sequence_dataset("euclidean", device)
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


def test_pair_blocks_respect_every_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FASTABX_MAX_LATTICE_ELEMENTS", "60")
    monkeypatch.setenv("FASTABX_GATHER_CHUNK_ROWS", "7")
    monkeypatch.setattr(Limits, "max_gathered_frames", 40)
    rng = np.random.default_rng(0)
    x, target = rng.integers(1, 9, 300), rng.integers(1, 9, 300)
    order = np.lexsort((x, target))
    x, target = x[order], target[order]
    blocks = sorted(pair_blocks(x, target))
    assert [start for start, _ in blocks] == [0, *(stop for _, stop in blocks[:-1])]
    assert blocks[-1][1] == 300
    for start, stop in blocks:
        rows, s1, s2 = stop - start, x[start:stop].max(), target[start]
        assert (target[start:stop] == s2).all()
        assert rows == 1 or (rows <= 7 and rows * s1 * s2 <= 60 and rows * max(s1, s2) <= 40)


def _mixed_lengths_dataset(device: torch.device) -> Dataset:
    """Return items of 1 to 12 frames, in unbalanced phones, contexts and speakers."""
    rng = np.random.default_rng(8)
    lengths = rng.integers(1, 13, 90)
    ends = lengths.cumsum()
    indices = {i: (int(end - length), int(end)) for i, (length, end) in enumerate(zip(lengths, ends, strict=True))}
    labels = {
        "phone": rng.choice(["a", "b", "c", "d"], 90, p=[0.4, 0.3, 0.2, 0.1]).tolist(),
        "context": rng.choice(["c1", "c2"], 90).tolist(),
        "speaker": rng.choice(["s1", "s2", "s3"], 90).tolist(),
    }
    features = torch.from_numpy(rng.standard_normal((int(ends[-1]), 3)).astype(np.float32))
    return Dataset(pl.DataFrame(labels), InMemoryAccessor(indices, features, device))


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
    task = Task(_mixed_lengths_dataset(device), on="phone", by=by, across=across, subsampler=subsampler)
    distance = distance_function("euclidean")
    if custom:
        distance = partial(distance)
    scores, sizes = score_task(task, distance, alignment=dtw_batch)
    assert scores == [float(abx_on_cell(cell, "euclidean")) for cell in task]
    assert sizes == [len(cell) for cell in task]


def test_every_engine_gives_the_same_constrained_scores(monkeypatch: pytest.MonkeyPatch, device: torch.device) -> None:
    task = Task(_mixed_lengths_dataset(device), on="phone", by=["context"])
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

    task = Task(_mixed_lengths_dataset(device), on="phone", by=["context", "speaker"])
    scores, _ = score_task(task, custom, alignment=dtw_batch)
    assert len(calls) < 6 < len(find_groups(task.cells))
    calls.clear()
    # Without the conditions, the groups are not known to have anything in common.
    precomputed = Task.from_cells(task.dataset, task.cells, is_symmetric=True)
    assert score_task(precomputed, custom, alignment=dtw_batch)[0] == scores
    assert len(calls) == len(find_groups(task.cells))


def _matrix_sizes(clusters: pl.DataFrame) -> list[tuple[int, int]]:
    """Return the number of distances in the matrix of each cluster, and how many the groups of the cluster have."""
    return [
        (len(set(chain(*cluster["index_x"]))) * len(set(chain(*cluster["targets"]))), cluster["pairs"].sum())
        for cluster in clusters.partition_by("cluster")
    ]


@pytest.mark.parametrize("max_pairs", [1, 1000, 2**25])
def test_shared_matrices_are_bounded(monkeypatch: pytest.MonkeyPatch, device: torch.device, max_pairs: int) -> None:
    use_engine(monkeypatch, "sliced")
    monkeypatch.setattr(Limits, "max_shared_pairs", max_pairs)
    task = Task(_mixed_lengths_dataset(device), on="phone", by=["speaker"])
    clusters, others = share_groups(task, find_groups(task.cells, ["speaker"]))
    shared = clusters.filter(pl.len().over("cluster") > 1)
    assert len(clusters) + len(others) == len(find_groups(task.cells))
    assert (len(shared) == 0) == (max_pairs == 1)
    assert all(computed <= 2 * max_pairs for computed, _ in _matrix_sizes(shared))
    scores, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    assert scores == [float(abx_on_cell(cell, "euclidean")) for cell in task]


@pytest.mark.parametrize("kept_frames", [0, 2**17])
def test_distances_between_keeps_the_order_of_its_inputs(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, kept_frames: int
) -> None:
    monkeypatch.setattr(Limits, "max_kept_frames", kept_frames)
    monkeypatch.setattr(Strategy, "launch_cost", {"cpu": 1, "cuda": 1})
    accessor = _mixed_lengths_dataset(device).accessor
    rng = np.random.default_rng(0)
    x, targets = rng.permutation(90)[:20], rng.integers(0, 90, 30)  # The targets may be repeated.
    distance = distance_function("euclidean")
    got = distances_between(accessor, x, targets, distance, alignment=dtw_batch)
    batch_x, batch_targets = accessor.batched(x), accessor.batched(targets)
    cost = distance(batch_x.data, batch_targets.data)
    assert torch.equal(got, dtw_batch(cost, batch_x.sizes, batch_targets.sizes, symmetric=False))


def test_distances_between_nothing_is_rejected(tiny_dataset: Dataset) -> None:
    empty = np.array([], dtype=np.int64)
    with pytest.raises(ValueError, match="nothing to compare"):
        distances_between(tiny_dataset.accessor, empty, empty, distance_function("euclidean"), alignment=dtw_batch)


@pytest.mark.parametrize("ratio", [1.25, 2.0, float("inf")])
def test_length_blocks_respect_every_bound(monkeypatch: pytest.MonkeyPatch, ratio: float) -> None:
    monkeypatch.setenv("FASTABX_GATHER_CHUNK_ROWS", "7")
    monkeypatch.setattr(Limits, "max_gathered_frames", 40)
    lengths = np.sort(np.random.default_rng(0).integers(1, 60, 300))
    blocks = length_blocks(lengths, ratio)
    assert [start for start, _ in blocks] == [0, *(stop for _, stop in blocks[:-1])]
    assert blocks[-1][1] == 300
    for start, stop in blocks:
        rows, longest = stop - start, lengths[stop - 1]
        assert longest <= ratio * lengths[start]
        assert rows == 1 or (rows <= 7 and rows * longest <= 40)


def test_matrix_blocks_trade_padding_for_launches() -> None:
    lengths = np.sort(np.random.default_rng(0).integers(1, 60, 300))
    numbers = [len(matrix_blocks(lengths, lengths, launch)[0]) for launch in (1, 10**6, 10**12)]
    assert numbers == sorted(numbers, reverse=True)
    assert numbers[0] > numbers[1] > numbers[2] == 1


def test_count_unique() -> None:
    lists = pl.Series([[0, 5], [5, 5, 7], [0], [9, 5]])
    assert count_unique(np.array([0, 0, 1, 0]), lists).tolist() == [4, 1]


@pytest.mark.usefixtures("engine")
def test_conditions_can_have_any_name(device: torch.device) -> None:
    """The labels of the user do not collide with the columns that describe the groups."""
    dataset = _mixed_lengths_dataset(device)
    names = {"context": "cluster", "speaker": "pairs"}
    renamed = Dataset(dataset.labels.rename(names), dataset.accessor)
    expected, _ = score_task(
        Task(dataset, on="phone", by=["context"], across=["speaker"]),
        distance_function("euclidean"),
        alignment=dtw_batch,
    )
    task = Task(renamed, on="phone", by=["cluster"], across=["pairs"])
    assert score_task(task, distance_function("euclidean"), alignment=dtw_batch)[0] == expected


@pytest.mark.parametrize("max_waste", [1, 2, 2**20])
def test_distances_computed_for_no_group_are_bounded(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, max_waste: int
) -> None:
    use_engine(monkeypatch, "sliced")
    monkeypatch.setattr(Strategy, "max_waste", max_waste)
    task = Task(_mixed_lengths_dataset(device), on="phone", by=["context", "speaker"])
    clusters, others = share_groups(task, find_groups(task.cells, ["context", "speaker"]))
    assert len(others) == 0
    waste = [computed / needed for computed, needed in _matrix_sizes(clusters)]
    assert max(waste) == 1 if max_waste == 1 else max(waste) > 1
    assert max(waste) <= max_waste
