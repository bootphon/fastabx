"""Tests for ``fastabx.limits``."""

import re
from pathlib import Path

import pytest

from fastabx.limits import InvalidEnvironmentVariableError, Limits, Tunable


@pytest.mark.parametrize(
    ("name", "default"),
    [
        ("max_lattice_elements", 2**26),
        ("max_score_chunk_rows", 8192),
        ("gather_chunk_rows", 8192),
        ("reduction_flush_cols", 262144),
        ("bootstrap_chunk_elems", 2**24),
    ],
)
def test_tunable_limits_are_read_lazily(monkeypatch: pytest.MonkeyPatch, name: str, default: int) -> None:
    """Read on every use, not once at import, so setting one after ``import fastabx`` still takes effect."""
    variable = f"FASTABX_{name.upper()}"
    monkeypatch.delenv(variable, raising=False)
    assert getattr(Limits, name) == default
    monkeypatch.setenv(variable, "7")
    assert getattr(Limits, name) == 7


def test_tunable_limits_are_the_documented_ones() -> None:
    """The names of the variables are derived from the code: renaming a limit must not silently break the docs."""
    tunable = {limit.variable for limit in vars(Limits).values() if isinstance(limit, Tunable)}
    section = (Path(__file__).parents[1] / "docs" / "api.md").read_text(encoding="utf-8").split("{ #perf-env }")[1]
    assert tunable == set(re.findall(r"^- `(FASTABX_\w+)`", section, flags=re.MULTILINE))


@pytest.mark.parametrize("value", ["", "eight", "3.5", "0", "-1"])
def test_chunk_env_vars_reject_bad_values(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    """A bad value fails where it is used, naming the variable, rather than making ``import fastabx`` raise."""
    monkeypatch.setenv("FASTABX_GATHER_CHUNK_ROWS", value)
    with pytest.raises(InvalidEnvironmentVariableError, match="FASTABX_GATHER_CHUNK_ROWS"):
        _ = Limits.gather_chunk_rows
