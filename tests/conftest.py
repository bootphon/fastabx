"""Pytest configuration and shared fixtures."""

from collections.abc import Iterator

import numpy as np
import polars as pl
import pytest
import torch
from hypothesis import settings

import fastabx.dataset
from fastabx import Dataset
from fastabx.accessor import InMemoryAccessor
from fastabx.utils import resolve_device

# Every test runs on CPU, and again on CUDA when a GPU is available.
DEVICES = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])

# Run more examples than hypothesis's default (100) so adversarial cases (e.g. the cosine
# antipodal boundary in test_distances.py) get explored harder by default. Individual tests
# can still override via their own ``@settings(...)`` decorator.
settings.register_profile("fastabx", max_examples=500, deadline=None)
settings.load_profile("fastabx")


def pytest_addoption(parser: pytest.Parser) -> None:
    """CLI arguments."""
    parser.addoption("--item", action="store", default=None, help="Path to the item file")
    parser.addoption("--features", action="store", default=None, help="Path to the features directory")


@pytest.fixture(scope="session", autouse=True, params=DEVICES, ids=str)
def device(request: pytest.FixtureRequest) -> Iterator[torch.device]:
    """Device of the current run, also used by the ``Dataset`` constructors when no device is given.

    Session-scoped so that pytest runs every test on one device before switching to the next, and so that
    hypothesis accepts it in ``@given`` tests.
    """
    current: torch.device = request.param
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            fastabx.dataset, "resolve_device", lambda device: resolve_device(current if device is None else device)
        )
        yield current


def in_memory(dataset: Dataset) -> InMemoryAccessor:
    """Accessor of a dataset, for the tests that read single items or check the in-memory layout.

    ``Dataset.accessor`` is typed as the ``Accessor`` protocol, which only has what the pipeline needs: this narrows
    it back to the implementation the constructors actually build.
    """
    assert isinstance(dataset.accessor, InMemoryAccessor)
    return dataset.accessor


def accessor_data(dataset: Dataset) -> torch.Tensor:
    """Concrete feature tensor of a dataset."""
    return in_memory(dataset).data


@pytest.fixture
def tiny_dataset() -> Dataset:
    """Small pooled (time-dim=1) dataset with phone / speaker / context labels.

    Designed so that on=phone has multiple values, by=context groups it, and
    across=speaker has at least two values per (phone, context) group.
    """
    rng = np.random.default_rng(0)
    n, d = 24, 4
    features = rng.standard_normal((n, d)).astype(np.float32)
    phones = ["a", "b", "c"] * 8
    speakers = (["s1"] * 12) + (["s2"] * 12)
    contexts = (["c1", "c2"] * 6) + (["c1", "c2"] * 6)
    labels = {"phone": phones, "speaker": speakers, "context": contexts}
    return Dataset.from_numpy(features, labels)


@pytest.fixture
def seq_dataset(device: torch.device) -> Dataset:
    """Dataset with variable time lengths per item (forces needs_alignment=True)."""
    rng = np.random.default_rng(1)
    d = 3
    phones = ["a", "b", "c"] * 6
    speakers = (["s1"] * 9) + (["s2"] * 9)
    lengths = [1 + (i % 3) + 1 for i in range(len(phones))]  # 2..4
    pieces, indices, cursor = [], {}, 0
    for i, length in enumerate(lengths):
        piece = rng.standard_normal((length, d)).astype(np.float32)
        pieces.append(piece)
        indices[i] = (cursor, cursor + length)
        cursor += length
    data = torch.from_numpy(np.concatenate(pieces, axis=0))
    labels = pl.DataFrame({"phone": phones, "speaker": speakers, "context": ["c1", "c2", "c1"] * 6})
    return Dataset(labels=labels, accessor=InMemoryAccessor(indices, data, device))
