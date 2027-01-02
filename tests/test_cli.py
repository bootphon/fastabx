"""Tests for the command line interface (``fastabx.__main__``)."""

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest
import torch

from fastabx.__main__ import build_parser, main
from fastabx.utils import print_fastabx_output


def test_cli_version() -> None:
    import importlib.metadata

    result = subprocess.run(
        [sys.executable, "-m", "fastabx", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    # The contract of ``--version`` is that the package version appears in stdout. The leading
    # program name depends on ``sys.argv[0]`` (and on argparse's interpretation of it across
    # Python versions / environments), so don't assert on it.
    assert importlib.metadata.version("fastabx") in result.stdout


def test_cli_requires_max_x_across_for_across_speaker(tmp_path: Path) -> None:
    item = tmp_path / "data.item"
    item.write_text("#file onset offset phone speaker prev-phone next-phone\nf1 0 0.1 a s1 # #\n")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "fastabx",
            str(item),
            str(tmp_path),
            "--max-size-group",
            "5",
            "--speaker",
            "across",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "--max-x-across" in result.stderr


def test_cli_parser_defaults_and_quiet() -> None:
    parser = build_parser()
    args = parser.parse_args(["a.item", "feats", "--max-size-group", "10"])
    assert args.frequency == Decimal(50)
    assert args.quiet is False
    quiet = parser.parse_args(["a.item", "feats", "--max-size-group", "10", "--quiet"])
    assert quiet.quiet is True


def test_cli_accepts_exact_fractional_frequency() -> None:
    parser = build_parser()
    args = parser.parse_args(["a.item", "feats", "--max-size-group", "10", "--frequency", "49.95"])
    assert args.frequency == Decimal("49.95")


@pytest.mark.parametrize("flag", ["--max-size-group", "--max-x-across"])
@pytest.mark.parametrize("value", ["0", "1"])
def test_cli_rejects_too_small_subsample_size(flag: str, value: str) -> None:
    """A size the ``Subsampler`` would reject is caught by the parser, with the usage rather than a traceback."""
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["a.item", "feats", "--max-size-group", "10", flag, value])


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--max-size-group", "many"), ("--frequency", "0"), ("--frequency", "fast")],
)
def test_cli_rejects_malformed_numbers(flag: str, value: str) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["a.item", "feats", "--max-size-group", "10", flag, value])


def test_cli_accepts_negative_subsample_size_to_disable() -> None:
    """A negative size disables the subsampling, and must stay accepted."""
    parser = build_parser()
    args = parser.parse_args(["a.item", "feats", "--max-size-group", "-1", "--max-x-across", "-1"])
    assert args.max_size_group == -1
    assert args.max_x_across == -1


def test_cli_help_has_no_default_on_required_argument() -> None:
    """``--max-size-group`` is required, so a "(default: None)" next to it would be a lie."""
    help_text = build_parser().format_help()
    assert "--max-size-group" in help_text
    assert "(default: 50)" in help_text  # --frequency still shows its default
    assert "(default: None)" not in help_text.split("--max-x-across")[0]


def test_cli_quiet_hides_progress_bars(tmp_path: Path) -> None:
    """``--quiet`` must silence both bars; the score still goes to stdout."""
    item = tmp_path / "data.item"
    # Phone and speaker must not be correlated, or every cell is empty and there is nothing to score.
    rows = [
        "#file onset offset #phone speaker prev-phone next-phone",
        *(f"f{i} 0.00 0.10 {'ab'[i % 2]} s{(i // 2) % 2} p1 n1" for i in range(8)),
    ]
    item.write_text("\n".join(rows) + "\n")
    for i in range(8):
        torch.save(torch.randn(6, 4), tmp_path / f"f{i}.pt")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "fastabx",
            str(item),
            str(tmp_path),
            "--max-size-group",
            "2",
            "--context",
            "any",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ABX error rate" in result.stdout
    assert "Building dataset" not in result.stderr
    assert "Scoring each cell" not in result.stderr


def _build_cli_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Build a tiny item file + matching features directory for CLI tests."""
    item = tmp_path / "data.item"
    item.write_text(
        "#file onset offset #phone prev-phone next-phone speaker\n"
        "f1 0.00 0.10 a # # s1\n"
        "f1 0.10 0.20 b # # s1\n"
        "f1 0.20 0.30 c # # s1\n"
        "f1 0.30 0.40 a # # s1\n"
        "f1 0.40 0.50 b # # s1\n"
        "f1 0.50 0.60 c # # s1\n"
        "f2 0.00 0.10 a # # s2\n"
        "f2 0.10 0.20 b # # s2\n"
        "f2 0.20 0.30 c # # s2\n"
        "f2 0.30 0.40 a # # s2\n"
        "f2 0.40 0.50 b # # s2\n"
        "f2 0.50 0.60 c # # s2\n"
    )
    feats_dir = tmp_path / "feats"
    feats_dir.mkdir()
    torch.manual_seed(0)
    torch.save(torch.randn(40, 4), feats_dir / "f1.pt")
    torch.save(torch.randn(40, 4), feats_dir / "f2.pt")
    return item, feats_dir


def test_main_missing_max_x_across_for_across_speaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In-process variant of the CLI error path, so it counts toward coverage."""
    item, feats = _build_cli_dataset(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fastabx",
            str(item),
            str(feats),
            "--max-size-group",
            "5",
            "--speaker",
            "across",
        ],
    )
    with pytest.raises(SystemExit):
        main()


def test_main_within_speaker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:

    item, feats = _build_cli_dataset(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fastabx",
            str(item),
            str(feats),
            "--max-size-group",
            "-1",  # disabled
            "--frequency",
            "50",
            "--speaker",
            "within",
            "--context",
            "any",
            "--distance",
            "euclidean",
        ],
    )
    monkeypatch.setenv("TQDM_DISABLE", "1")
    main()
    out = capsys.readouterr().out
    assert "ABX error rate" in out


def test_main_output_json_device_and_write_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--output json, --device and --write-csv all reach their destination."""
    import json as json_module

    item, feats = _build_cli_dataset(tmp_path)
    csv = tmp_path / "cells.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fastabx",
            str(item),
            str(feats),
            "--max-size-group",
            "-1",
            "--distance",
            "euclidean",
            "--context",
            "any",
            "--device",
            "cpu",
            "--output",
            "json",
            "--write-csv",
            str(csv),
        ],
    )
    monkeypatch.setenv("TQDM_DISABLE", "1")
    main()
    payload = json_module.loads(capsys.readouterr().out)
    assert 0.0 <= payload["score"] <= 1.0
    assert payload["device"] == "cpu"
    assert payload["write_csv"] == str(csv)
    assert "output" not in payload  # consumed by the formatter itself
    assert csv.exists()
    assert csv.read_text().splitlines()[0].endswith("score,size")


def test_main_defaults_to_text_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without --output, the CLI prints the human-readable line."""
    item, feats = _build_cli_dataset(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["fastabx", str(item), str(feats), "--max-size-group", "-1", "--context", "any"],
    )
    monkeypatch.setenv("TQDM_DISABLE", "1")
    main()
    assert "ABX error rate" in capsys.readouterr().out


def test_main_across_speaker_with_disabled_x_across(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:

    item, feats = _build_cli_dataset(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fastabx",
            str(item),
            str(feats),
            "--max-size-group",
            "-1",
            "--max-x-across",
            "-1",  # disabled
            "--frequency",
            "50",
            "--speaker",
            "across",
            "--context",
            "any",
            "--distance",
            "euclidean",
        ],
    )
    monkeypatch.setenv("TQDM_DISABLE", "1")
    main()
    out = capsys.readouterr().out
    assert "ABX error rate" in out


def test_print_fastabx_output_default_format(capsys: pytest.CaptureFixture[str]) -> None:
    print_fastabx_output(0.1234, item="foo")
    out = capsys.readouterr().out
    assert "ABX error rate" in out
    assert "12.340%" in out


def test_print_fastabx_output_json(capsys: pytest.CaptureFixture[str]) -> None:
    print_fastabx_output(0.5, "json", item="x", count=3)
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"item": "x", "count": 3, "score": 0.5}
