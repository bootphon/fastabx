"""Tests for ``fastabx.utils``."""

import json

import pytest
import torch

from fastabx.utils import display_name, print_fastabx_output, resolve_device, with_librilight_bug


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


def test_print_fastabx_output_default_format(capsys: pytest.CaptureFixture[str]) -> None:
    print_fastabx_output(0.1234, item="foo")
    out = capsys.readouterr().out
    assert "ABX error rate" in out
    assert "12.340%" in out


def test_print_fastabx_output_json(capsys: pytest.CaptureFixture[str]) -> None:
    print_fastabx_output(0.5, "json", item="x", count=3)
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"item": "x", "count": 3, "score": 0.5}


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
