"""Tests for ``fastabx.engine.plan``: how the groups are split, clustered and cut into blocks."""

from itertools import chain

import numpy as np
import polars as pl
import pytest
import torch
from torchdtw import dtw_batch

from fastabx import Dataset, Task
from fastabx.distance import abx_on_cell, distance_function
from fastabx.engine.distances import compare_small_groups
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
from tests.engines import MANY_AT_A_TIME, mixed_lengths_dataset, use_engine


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
    assert list(compare_small_groups(task, small, custom, alignment=dtw_batch)) == []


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


def _matrix_sizes(clusters: pl.DataFrame) -> list[tuple[int, int]]:
    """Return the number of distances in the matrix of each cluster, and how many the groups of the cluster have."""
    return [
        (len(set(chain(*cluster["index_x"]))) * len(set(chain(*cluster["targets"]))), int(cluster["pairs"].sum()))
        for cluster in clusters.partition_by("cluster")
    ]


@pytest.mark.parametrize("max_pairs", [1, 1000, 2**25])
def test_shared_matrices_are_bounded(monkeypatch: pytest.MonkeyPatch, device: torch.device, max_pairs: int) -> None:
    use_engine(monkeypatch, "sliced")
    monkeypatch.setattr(Limits, "max_shared_pairs", max_pairs)
    task = Task(mixed_lengths_dataset(device), on="phone", by=["speaker"])
    clusters, others = share_groups(task, find_groups(task.cells, ["speaker"]))
    shared = clusters.filter(pl.len().over("cluster") > 1)
    assert len(clusters) + len(others) == len(find_groups(task.cells))
    assert (len(shared) == 0) == (max_pairs == 1)
    assert all(computed <= 2 * max_pairs for computed, _ in _matrix_sizes(shared))
    scores, _ = score_task(task, distance_function("euclidean"), alignment=dtw_batch)
    assert scores == [float(abx_on_cell(cell, "euclidean")) for cell in task]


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


@pytest.mark.parametrize("max_waste", [1, 2, 2**20])
def test_distances_computed_for_no_group_are_bounded(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, max_waste: int
) -> None:
    use_engine(monkeypatch, "sliced")
    monkeypatch.setattr(Strategy, "max_waste", max_waste)
    task = Task(mixed_lengths_dataset(device), on="phone", by=["context", "speaker"])
    clusters, others = share_groups(task, find_groups(task.cells, ["context", "speaker"]))
    assert len(others) == 0
    waste = [computed / needed for computed, needed in _matrix_sizes(clusters)]
    assert max(waste) == 1 if max_waste == 1 else max(waste) > 1
    assert max(waste) <= max_waste
