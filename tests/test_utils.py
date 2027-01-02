"""Tests for ``fastabx.utils``."""

from collections.abc import Callable

import pytest
import torch

from fastabx.utils import (
    InvalidEnvironmentVariableError,
    display_name,
    gather_chunk_rows,
    max_score_chunk_rows,
    reduction_flush_cols,
    resolve_device,
    with_librilight_bug,
)


@pytest.mark.parametrize(
    ("reader", "name", "default"),
    [
        (max_score_chunk_rows, "FASTABX_MAX_SCORE_CHUNK_ROWS", 8192),
        (gather_chunk_rows, "FASTABX_GATHER_CHUNK_ROWS", 8192),
        (reduction_flush_cols, "FASTABX_REDUCTION_FLUSH_COLS", 262144),
    ],
)
def test_chunk_env_vars_are_read_lazily(
    monkeypatch: pytest.MonkeyPatch, reader: Callable[[], int], name: str, default: int
) -> None:
    """Read on every use, not once at import, so setting one after ``import fastabx`` still takes effect."""
    monkeypatch.delenv(name, raising=False)
    assert reader() == default
    monkeypatch.setenv(name, "7")
    assert reader() == 7


@pytest.mark.parametrize("value", ["", "eight", "3.5", "0", "-1"])
def test_chunk_env_vars_reject_bad_values(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    """A bad value fails where it is used, naming the variable, rather than making ``import fastabx`` raise."""
    monkeypatch.setenv("FASTABX_GATHER_CHUNK_ROWS", value)
    with pytest.raises(InvalidEnvironmentVariableError, match="FASTABX_GATHER_CHUNK_ROWS"):
        gather_chunk_rows()


def test_with_librilight_bug_default_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FASTABX_WITH_LIBRILIGHT_BUG", raising=False)
    assert with_librilight_bug() is False
    monkeypatch.setenv("FASTABX_WITH_LIBRILIGHT_BUG", "1")
    assert with_librilight_bug() is True
    monkeypatch.setenv("FASTABX_WITH_LIBRILIGHT_BUG", "0")
    assert with_librilight_bug() is False


def test_hide_progress_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    """TQDM_DISABLE wins over the progress argument, in both directions."""
    from fastabx.utils import hide_progress

    monkeypatch.delenv("TQDM_DISABLE", raising=False)
    assert hide_progress(progress=True) is False
    assert hide_progress(progress=False) is True
    monkeypatch.setenv("TQDM_DISABLE", "1")
    assert hide_progress(progress=True) is True
    assert hide_progress(progress=False) is True


def test_display_name_of_str_and_callables() -> None:
    def custom(_a: object, _b: object) -> None: ...

    class Custom:
        def __call__(self, _a: object, _b: object) -> None: ...

    assert display_name("angular") == "angular"
    assert display_name(custom) == "custom"
    assert display_name(Custom()) == "Custom"


def test_resolve_device() -> None:
    assert resolve_device(None) == (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")
    assert resolve_device("cuda:1") == torch.device("cuda:1")
