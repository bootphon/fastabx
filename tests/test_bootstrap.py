"""Tests for ``BootstrapScore``: the weighted engine against brute-force references."""

import numpy as np
import polars as pl
import pytest
import torch

from fastabx import (
    AcrossGroupSubsampler,
    BootstrapGroupsError,
    BootstrapScore,
    Dataset,
    InMemoryAccessor,
    InputTypeError,
    Score,
    SizeSubsampler,
    Subsampler,
    Task,
    bootstrap,
)
from fastabx.distance import DistanceName
from fastabx.engine.count import GroupMask
from fastabx.engine.resample import weighted_contributions
from fastabx.score import draw_group, draw_weights
from tests.engines import ENGINES, mixed_lengths_dataset, sequence_dataset, use_engine
from tests.replicates import collapsed_replicates

# How far the bootstrap SD may drift from the true sampling SD before the calibration test fails.
SD_RATIO_BOUNDS = (0.5, 2.0)
# X and A from different contexts, and B from the context of X: the valid (x, a) pairs depend on b.
CONSTRAINTS = [pl.col("context_a") != pl.col("context_x"), pl.col("context_b") == pl.col("context_x")]


def _dataset(n: int = 60, d: int = 8, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    features = rng.standard_normal((n, d)).astype(np.float32)
    labels = {
        "phone": ["a", "b", "c"] * (n // 3),
        "speaker": (["s1"] * (n // 2)) + (["s2"] * (n // 2)),
        "context": ["c1", "c2"] * (n // 2),
    }
    return Dataset.from_numpy(features, labels)


def _brute_force_cell(
    xa: torch.Tensor,
    b: torch.Tensor,
    wx: np.ndarray,
    wa: np.ndarray,
    wb: np.ndarray,
    valid: np.ndarray | None = None,
) -> float:
    """Weighted ABX error rate of one symmetric cell, computed with explicit Python loops.

    ``valid`` is an optional ``(na, na, nb)`` mask of the triplets allowed by constraints.
    """
    dxa = torch.cdist(xa, xa)
    dxb = torch.cdist(xa, b)
    num = den = 0.0
    for x in range(len(xa)):
        for a in range(len(xa)):
            if x == a:
                continue
            for bi in range(len(b)):
                if valid is not None and not valid[x, a, bi]:
                    continue
                delta = (dxa[x, a] - dxb[x, bi]).item()
                s = 1.0 if delta < 0 else (0.5 if delta == 0 else 0.0)
                num += wx[x] * wa[a] * wb[bi] * s
                den += wx[x] * wa[a] * wb[bi]
    return 1 - num / den if den > 0 else float("nan")


def test_weighted_contributions_match_brute_force() -> None:
    """The chunked contraction must equal an explicit triple loop, ties included."""
    rng = np.random.default_rng(0)
    nx, na, nb, n_rep = 5, 5, 7, 4
    dxa = torch.from_numpy(rng.integers(0, 4, (nx, na)).astype(np.float32))  # small ints => real ties
    dxb = torch.from_numpy(rng.integers(0, 4, (nx, nb)).astype(np.float32))
    wx = torch.from_numpy(rng.integers(0, 3, (n_rep, nx)).astype(np.float32))
    wa = torch.from_numpy(rng.integers(0, 3, (n_rep, na)).astype(np.float32))

    got, valid = weighted_contributions(dxa, dxb, wx, wa)
    assert valid is None
    expected = np.zeros((n_rep, nb))
    for r in range(n_rep):
        for bi in range(nb):
            for x in range(nx):
                for a in range(na):
                    delta = (dxa[x, a] - dxb[x, bi]).item()
                    doubled = 2 if delta < 0 else (1 if delta == 0 else 0)
                    expected[r, bi] += wx[r, x].item() * wa[r, a].item() * doubled
    assert np.array_equal(got.numpy(), expected)


@pytest.fixture
def identity_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    """Draw each datapoint exactly once in every replicate."""

    def draw_once(group: list[int], *, n_replicates: int, seed: int) -> np.ndarray:  # ruff: ignore[unused-function-parameter]
        return np.ones((n_replicates, len(group)), dtype=np.int64)

    monkeypatch.setattr("fastabx.score.draw_group", draw_once)


def _sequence_score(
    *, across: bool, distance: DistanceName = "euclidean", n_replicates: int, seed: int = 0, device: torch.device
) -> BootstrapScore:
    by, across_ = (["context"], ["speaker"]) if across else (["context", "speaker"], [])
    dataset = sequence_dataset(distance, device) if distance == "identical" else mixed_lengths_dataset(device)
    task = Task(dataset, on="phone", by=by, across=across_)
    return BootstrapScore(task, distance, n_replicates=n_replicates, seed=seed, progress=False)


@pytest.mark.parametrize("across", [False, True])
@pytest.mark.parametrize("engine", ENGINES)
def test_replicates_do_not_depend_on_the_engine(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, engine: str, *, across: bool
) -> None:
    """However the groups are scored, and in chunks of any size, the replicates are the same."""
    expected = _sequence_score(across=across, n_replicates=7, seed=3, device=device).replicates
    use_engine(monkeypatch, engine)
    for chunk in (1, 50, 2**24):
        monkeypatch.setenv("FASTABX_BOOTSTRAP_CHUNK_ELEMS", str(chunk))
        got = _sequence_score(across=across, n_replicates=7, seed=3, device=device).replicates
        assert np.array_equal(got[1], expected[1], equal_nan=True)
        assert np.allclose(got[0], expected[0], atol=1e-12, equal_nan=True)


@pytest.mark.usefixtures("identity_draws")
@pytest.mark.parametrize("across", [False, True])
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("distance", ["angular", "identical"])  # The second one has many ties.
def test_identity_draws_give_the_point_estimate_with_every_engine(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, distance: DistanceName, engine: str, *, across: bool
) -> None:
    use_engine(monkeypatch, engine)
    score = _sequence_score(across=across, distance=distance, n_replicates=2, device=device)
    scores, sizes = score.replicates
    for replicate in range(2):
        assert np.array_equal(scores[:, replicate], score.cells["score"].to_numpy())
        assert np.array_equal(sizes[:, replicate], score.cells["size"].to_numpy())


@pytest.mark.usefixtures("identity_draws")
def test_identity_draws_reproduce_the_collapsed_point_estimate() -> None:
    score = BootstrapScore(Task(_dataset(), on="phone", by=["speaker"]), "euclidean", n_replicates=3, seed=0)
    point = score.collapse(levels=["phone", "speaker"])
    assert np.allclose(collapsed_replicates(score, levels=["phone", "speaker"]), point, atol=1e-12)


@pytest.mark.parametrize("engine", ENGINES)
def test_bootstrap_cell_score_matches_brute_force(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    """End-to-end: a per-cell replicate score must equal an explicit loop over the drawn multiplicities."""
    use_engine(monkeypatch, engine)
    dataset = _dataset(n=30, d=5, seed=3)
    task = Task(dataset, on="phone", by=["speaker"])
    score = BootstrapScore(task, "euclidean", n_replicates=4, seed=7)
    scores = score.replicates[0]

    assert isinstance(dataset.accessor, InMemoryAccessor)
    data = dataset.accessor.data
    for cell in range(len(task)):
        index_a = task.cells[cell, "index_a"].to_list()
        index_b = task.cells[cell, "index_b"].to_list()
        wa, wb = (draw_group(index, n_replicates=4, seed=7) for index in (index_a, index_b))
        xa = data[index_a].squeeze(1) if data.ndim == 3 else data[index_a]
        b = data[index_b].squeeze(1) if data.ndim == 3 else data[index_b]
        for replicate in range(4):
            expected = _brute_force_cell(xa, b, wa[replicate], wa[replicate], wb[replicate])
            assert scores[cell, replicate] == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("across", [False, True])
def test_each_group_is_drawn_once_per_replicate(across: bool) -> None:
    """A datapoint has the same weight in every cell, and every group keeps its size."""
    dataset = _dataset()
    by, across_ = ([], ["speaker"]) if across else (["speaker"], [])
    task = Task(dataset, on="phone", by=by, across=across_)
    weights = draw_weights(task, n_replicates=5, seed=0)
    assert weights.shape == (5, len(dataset.labels))
    for index in (
        dataset.labels.with_row_index().group_by("phone", "speaker", maintain_order=True).agg("index")["index"]
    ):
        assert (weights[:, index].sum(axis=1) == len(index)).all()
        assert np.array_equal(weights[:, index], draw_group(index.to_list(), n_replicates=5, seed=0))


def test_datapoints_in_no_cell_are_not_drawn() -> None:
    task = Task(_dataset(), on="phone", by=["speaker"])
    of_s1 = Task.from_cells(task.dataset, task.cells.filter(speaker="s1"), is_symmetric=True)
    weights, of_all = (draw_weights(t, n_replicates=4, seed=0) for t in (of_s1, task))
    in_s1 = (task.dataset.labels["speaker"] == "s1").to_numpy()
    assert not weights[:, ~in_s1].any()
    # The draw of a group does not depend on the other groups of the task.
    assert np.array_equal(weights[:, in_s1], of_all[:, in_s1])


def test_bootstrap_is_centred_on_the_point_estimate() -> None:
    """The bootstrap distribution must be centred on the point estimate (no duplicate-item bias)."""
    dataset = _dataset(n=90, d=6, seed=11)
    task = Task(dataset, on="phone", by=["speaker"])
    score = BootstrapScore(task, "euclidean", n_replicates=200, seed=0)
    point = score.collapse(levels=["phone", "speaker"])
    replicates = collapsed_replicates(score, levels=["phone", "speaker"])
    standard_error = np.nanstd(replicates) / np.sqrt(len(replicates))
    assert abs(np.nanmean(replicates) - point) < 5 * standard_error


def test_across_task_bootstrap_runs_and_is_centred() -> None:
    """The asymmetric (across) path: X and A are distinct pools, drawn independently."""
    dataset = _dataset(n=90, d=6, seed=5)
    task = Task(dataset, on="phone", by=["context"], across=["speaker"])
    score = BootstrapScore(task, "euclidean", n_replicates=200, seed=0)
    point = score.collapse(levels=["phone", "context"])
    replicates = collapsed_replicates(score, levels=["phone", "context"])
    standard_error = np.nanstd(replicates) / np.sqrt(len(replicates))
    assert abs(np.nanmean(replicates) - point) < 5 * standard_error


def test_bootstrap_sd_recovers_the_true_sampling_sd() -> None:
    """Calibration: the bootstrap SD on one dataset must match the SD across independent datasets.

    Ground truth comes from redrawing the data many times from the same generative process. This is the
    property that actually matters — centring alone would still pass if the weights were scaled wrongly.
    """
    n_phones, n_speakers, per_cell, dim = 5, 3, 10, 12
    means = np.random.default_rng(0).standard_normal((n_phones, dim))
    labels = {
        "phone": [f"p{p}" for p in range(n_phones) for _ in range(n_speakers * per_cell)],
        "speaker": [f"s{s}" for _ in range(n_phones) for s in range(n_speakers) for _ in range(per_cell)],
    }

    def draw(seed: int) -> Dataset:
        rng = np.random.default_rng(seed)
        features = np.stack(
            [means[int(phone[1:])] + 1.6 * rng.standard_normal(dim) for phone in labels["phone"]]
        ).astype(np.float32)
        return Dataset.from_numpy(features, labels)

    levels = ["phone", "speaker"]
    monte_carlo = np.array(
        [
            Score(Task(draw(1000 + seed), on="phone", by=levels[1:]), "euclidean").collapse(levels=levels)
            for seed in range(40)
        ]
    )
    score = BootstrapScore(Task(draw(1000), on="phone", by=["speaker"]), "euclidean", n_replicates=300, seed=0)
    ratio = np.nanstd(collapsed_replicates(score, levels=levels), ddof=1) / monte_carlo.std(ddof=1)
    assert SD_RATIO_BOUNDS[0] < ratio < SD_RATIO_BOUNDS[1], f"bootstrap SD is {ratio:.2f}x the true sampling SD"


def test_confidence_interval_brackets_the_point_estimate() -> None:
    dataset = _dataset(n=90, d=6, seed=2)
    task = Task(dataset, on="phone", by=["speaker"])
    score = BootstrapScore(task, "euclidean", n_replicates=200, seed=0)
    point = score.collapse(levels=["phone", "speaker"])
    low, high = np.nanpercentile(collapsed_replicates(score, levels=["phone", "speaker"]), [2.5, 97.5])
    assert low < point < high


def test_weighted_collapse_of_replicates() -> None:
    dataset = _dataset(n=60, d=6, seed=4)
    task = Task(dataset, on="phone", by=["speaker"])
    score = BootstrapScore(task, "euclidean", n_replicates=50, seed=0)
    replicates = bootstrap(score, weighted=True)["score"].to_numpy()
    assert replicates.shape == (50,)
    assert np.isfinite(replicates).all()


def test_bootstrap_score_has_the_same_point_estimate() -> None:
    """Adding a Bootstrap must leave the point estimate bit-identical."""
    dataset = _dataset(seed=8)
    task = Task(dataset, on="phone", by=["speaker"])
    plain = Score(task, "euclidean").cells
    with_bootstrap = BootstrapScore(task, "euclidean", n_replicates=4, seed=0).cells
    assert plain.equals(with_bootstrap)


def test_seed_reproducibility_and_sensitivity() -> None:
    dataset = _dataset(seed=9)
    task = Task(dataset, on="phone", by=["speaker"])
    levels = ["phone", "speaker"]
    first = collapsed_replicates(BootstrapScore(task, "euclidean", n_replicates=20, seed=0), levels=levels)
    same = collapsed_replicates(BootstrapScore(task, "euclidean", n_replicates=20, seed=0), levels=levels)
    other = collapsed_replicates(BootstrapScore(task, "euclidean", n_replicates=20, seed=1), levels=levels)
    assert np.array_equal(first, same)
    assert not np.array_equal(first, other)


def test_degenerate_replicates_are_null_not_biased() -> None:
    """A cell with na=2 whose two draws collide has no valid pair: it must be null, not scored."""
    rng = np.random.default_rng(0)
    features = rng.standard_normal((8, 4)).astype(np.float32)
    labels = {"phone": ["a", "a", "b", "b", "c", "c", "a", "b"], "speaker": ["s1"] * 8}
    dataset = Dataset.from_numpy(features, labels)
    task = Task(dataset, on="phone", by=["speaker"])
    score = BootstrapScore(task, "euclidean", n_replicates=100, seed=0)
    scores, sizes = score.replicates
    assert np.isnan(scores).any(), "expected some degenerate replicates on tiny cells"
    # Wherever the score is null the size must be null too, and vice versa.
    assert np.array_equal(np.isnan(scores), np.isnan(sizes))
    # Non-degenerate replicates stay in [0, 1].
    finite = scores[~np.isnan(scores)]
    assert ((finite >= 0) & (finite <= 1)).all()


@pytest.mark.parametrize("subsampler", [Subsampler(3, None), SizeSubsampler(3), Subsampler(3, 2)])
def test_bootstrap_on_incomplete_groups_raises(subsampler: Subsampler | SizeSubsampler) -> None:
    task = Task(_dataset(), on="phone", across=["speaker"], subsampler=subsampler)
    with pytest.raises(BootstrapGroupsError, match="6 groups"):
        BootstrapScore(task, "euclidean", n_replicates=2)


@pytest.mark.parametrize(
    "subsampler", [AcrossGroupSubsampler(2), Subsampler(None, 2), Subsampler(1000, None), Subsampler(None, None)]
)
def test_bootstrap_on_subsampled_cells(subsampler: Subsampler | AcrossGroupSubsampler) -> None:
    """Subsamplers that leave the groups complete are allowed: the cells that are kept have the same replicates."""
    rng = np.random.default_rng(0)
    labels = {"phone": ["a", "b"] * 40, "speaker": [f"s{i // 16}" for i in range(80)]}
    dataset = Dataset.from_numpy(rng.standard_normal((80, 4)).astype(np.float32), labels)
    full, kept = (Task(dataset, on="phone", across=["speaker"], subsampler=s) for s in (None, subsampler))
    replicates = {}
    for name, task in (("full", full), ("kept", kept)):
        score = BootstrapScore(task, "euclidean", n_replicates=6)
        keys = score.cells.select("phone", "phone_b", "speaker", "speaker_x").rows()
        replicates[name] = dict(zip(keys, score.replicates[0], strict=True))
    assert len(replicates["kept"]) == len(kept)
    for key, scores in replicates["kept"].items():
        assert np.allclose(scores, replicates["full"][key], atol=1e-12, equal_nan=True)


def test_bootstrap_on_precomputed_cells() -> None:
    """The cells of a task give the same replicates when they are precomputed, as their groups do not overlap."""
    task = Task(_dataset(), on="phone", by=["speaker"])
    precomputed = Task.from_cells(task.dataset, task.cells, is_symmetric=True)
    expected, got = (BootstrapScore(t, "euclidean", n_replicates=4).replicates for t in (task, precomputed))
    assert np.array_equal(got[0], expected[0], equal_nan=True)


@pytest.mark.parametrize("index_b", [[2, 5], [3, 3]])
def test_bootstrap_on_overlapping_groups_raises(index_b: list[int]) -> None:
    cells = pl.DataFrame({"index_a": [[0, 1, 2]], "index_b": [index_b], "index_x": [[0, 1, 2]]})
    task = Task.from_cells(_dataset(), cells, is_symmetric=True)
    with pytest.raises(BootstrapGroupsError, match="1 datapoints"):
        BootstrapScore(task, "euclidean", n_replicates=2)


@pytest.mark.usefixtures("identity_draws")
@pytest.mark.parametrize("across", [False, True])
def test_identity_weights_with_constraints_reproduce_the_point_estimate(across: bool) -> None:
    """Weights of 1 everywhere must give the constrained point estimate, null cells included."""
    by, across_ = ([], ["speaker"]) if across else (["speaker"], [])
    task = Task(_dataset(), on="phone", by=by, across=across_)
    # Every cell whose X comes from s2 is left with no valid triplet.
    constraints = [*CONSTRAINTS, pl.col("speaker_x") == "s1"]
    score = BootstrapScore(task, "euclidean", constraints=constraints, n_replicates=2, seed=0)
    scores, sizes = score.replicates
    point = score.cells.select(pl.col("score", "size").cast(pl.Float64).fill_null(np.nan)).to_numpy()
    assert np.isnan(point[:, 0]).any()
    assert not np.isnan(point[:, 0]).all()
    for replicate in range(2):
        assert np.allclose(scores[:, replicate], point[:, 0], atol=1e-6, equal_nan=True)
        assert np.allclose(sizes[:, replicate], point[:, 1], equal_nan=True)


def _constrained_mask(contexts: np.ndarray, index_a: list[int], index_b: list[int]) -> np.ndarray:
    """``(na, na, nb)`` mask of :data:`CONSTRAINTS` in a symmetric cell (X is drawn from the A pool)."""
    context_a, context_b = contexts[index_a], contexts[index_b]
    return (context_a[:, None, None] != context_a[None, :, None]) & (
        context_b[None, None, :] == context_a[:, None, None]
    )


def test_constrained_bootstrap_cell_score_matches_brute_force() -> None:
    """End-to-end: with constraints, a replicate only reweights the valid triplets of each cell."""
    dataset = _dataset(n=30, d=5, seed=3)
    contexts = dataset.labels["context"].to_numpy()
    task = Task(dataset, on="phone", by=["speaker"])
    scores = BootstrapScore(task, "euclidean", constraints=CONSTRAINTS, n_replicates=6, seed=7).replicates[0]

    assert isinstance(dataset.accessor, InMemoryAccessor)
    data = dataset.accessor.data
    for cell in range(len(task)):
        index_a = task.cells[cell, "index_a"].to_list()
        index_b = task.cells[cell, "index_b"].to_list()
        wa, wb = (draw_group(index, n_replicates=6, seed=7) for index in (index_a, index_b))
        valid = _constrained_mask(contexts, index_a, index_b)
        xa = data[index_a].squeeze(1) if data.ndim == 3 else data[index_a]
        b = data[index_b].squeeze(1) if data.ndim == 3 else data[index_b]
        for replicate in range(6):
            assert scores[cell, replicate] == pytest.approx(
                _brute_force_cell(xa, b, wa[replicate], wa[replicate], wb[replicate], valid), abs=1e-5, nan_ok=True
            )


def test_weighted_contributions_with_a_full_mask_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    class FullMask(GroupMask):
        def block(self, start: int, end: int) -> torch.Tensor:
            return torch.ones((len(self.x), len(self.a), end - start), dtype=torch.bool)

    rng = np.random.default_rng(2)
    dxa = torch.from_numpy(rng.standard_normal((4, 5)).astype(np.float32))
    dxb = torch.from_numpy(rng.standard_normal((4, 9)).astype(np.float32))
    wx = torch.from_numpy(rng.integers(0, 3, (3, 4)).astype(np.float32))
    wa = torch.from_numpy(rng.integers(0, 3, (3, 5)).astype(np.float32))
    mask = FullMask(None, x=torch.arange(4), a=torch.arange(5), b=torch.arange(9))  # ty: ignore[invalid-argument-type]
    expected, _ = weighted_contributions(dxa, dxb, wx, wa)
    monkeypatch.setenv("FASTABX_BOOTSTRAP_CHUNK_ELEMS", "1")
    doubled, valid = weighted_contributions(dxa, dxb, wx, wa, mask)
    assert valid is not None
    assert torch.equal(doubled, expected)
    assert torch.equal(valid, (wx.sum(1) * wa.sum(1)).unsqueeze(1).expand(-1, 9))


@pytest.mark.parametrize("kwargs", [{"n_replicates": 2.5}, {"n_replicates": True}, {"n_replicates": 10, "seed": "0"}])
def test_parameters_must_be_integers(kwargs: dict) -> None:
    with pytest.raises(InputTypeError):
        BootstrapScore(Task(_dataset(), on="phone"), "euclidean", **kwargs)


@pytest.mark.parametrize("kwargs", [{"n_replicates": 0}, {"n_replicates": -1}, {"n_replicates": 10, "seed": -1}])
def test_parameters_must_be_in_range(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="must be at least"):
        BootstrapScore(Task(_dataset(), on="phone"), "euclidean", **kwargs)


def test_repr() -> None:
    dataset = _dataset()
    task = Task(dataset, on="phone", by=["speaker"])
    assert repr(BootstrapScore(task, "euclidean", n_replicates=5)) == (
        "BootstrapScore(12 cells, euclidean distance, dtw alignment, 5 bootstrap replicates)"
    )
    assert repr(Score(task, "euclidean")) == "Score(12 cells, euclidean distance, dtw alignment)"


def test_dtw_path_bootstrap(seq_dataset: Dataset) -> None:
    """Variable-length items (DTW) must go through the same weighted reduction."""
    task = Task(seq_dataset, on="phone", by=["speaker"])
    score = BootstrapScore(task, "euclidean", n_replicates=30, seed=0)
    replicates = collapsed_replicates(score, levels=["phone", "speaker"])
    assert replicates.shape == (30,)
    assert np.isfinite(replicates).any()
