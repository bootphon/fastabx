"""Tests for loading item files, times, and the frames of the items (``fastabx.dataset``)."""

import json
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest
import torch

from fastabx.dataset import (
    EmptyFeaturesError,
    FeaturesSizeError,
    FrequencyTypeError,
    InvalidItemFileError,
    NonFiniteError,
    TimesArrayDimensionError,
    TimesArrayFrontiersError,
    decimal_frequency,
    find_all_files,
    item_frontiers,
    load_data_from_item,
    load_data_from_item_with_times,
    read_labels,
)


def test_read_labels_item(tmp_path: Path) -> None:
    path = tmp_path / "data.item"
    path.write_text("#file onset offset phone\nf1 0.1 0.2 a\nf1 0.3 0.4 b\n")
    df = read_labels(path, "#file", "onset", "offset")
    assert df.columns == ["#file", "onset", "offset", "phone"]
    assert df["onset"].dtype == pl.Decimal
    assert df["offset"].dtype == pl.Decimal


def test_read_labels_csv(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("#file,onset,offset,phone\nf1,0.1,0.2,a\n")
    df = read_labels(path, "#file", "onset", "offset")
    assert df.columns == ["#file", "onset", "offset", "phone"]


def test_read_labels_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"#file": "f1", "onset": "0.1", "offset": "0.2", "phone": "a"}) + "\n")
    df = read_labels(path, "#file", "onset", "offset")
    assert df.columns == ["#file", "onset", "offset", "phone"]


def test_read_labels_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "data.bogus"
    path.write_text("noop")
    with pytest.raises(InvalidItemFileError, match="not supported"):
        read_labels(path, "#file", "onset", "offset")


def test_decimal_frequency_accepts_int_str_decimal() -> None:
    assert decimal_frequency(50) == Decimal(50)
    assert decimal_frequency("50.5") == Decimal("50.5")
    assert decimal_frequency(Decimal(100)) == Decimal(100)
    with pytest.raises(FrequencyTypeError):
        decimal_frequency(50.0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(FrequencyTypeError):
        decimal_frequency(frequency=True)


def test_item_frontiers_basic() -> None:
    # frequency=10 Hz: (onset*10 - 0.5).ceil() / (offset*10 - 0.5).floor()
    df = pl.DataFrame(
        {
            "onset": [Decimal("0.1"), Decimal("0.3")],
            "offset": [Decimal("0.3"), Decimal("0.5")],
        }
    )
    start, end, left, right = item_frontiers(10, "onset", "offset")
    out = df.select(start, end, left, right)
    assert out["start"].to_list() == [1, 3]
    assert out["end"].to_list() == [3, 5]  # +1 vs floor because librilight bug is off by default


def test_librilight_bug_changes_frontiers(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastabx.dataset import item_frontiers

    df = pl.DataFrame(
        {
            "onset": [Decimal("0.1")],
            "offset": [Decimal("0.3")],
        }
    )

    monkeypatch.delenv("FASTABX_WITH_LIBRILIGHT_BUG", raising=False)
    _, end, *_ = item_frontiers(10, "onset", "offset")
    end_default = df.select(end)["end"][0]

    monkeypatch.setenv("FASTABX_WITH_LIBRILIGHT_BUG", "1")
    _, end, *_ = item_frontiers(10, "onset", "offset")
    end_buggy = df.select(end)["end"][0]
    assert end_default - end_buggy == 1


def test_find_all_files(tmp_path: Path) -> None:
    (tmp_path / "a.pt").write_bytes(b"x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.pt").write_bytes(b"x")
    (tmp_path / "skip.txt").write_bytes(b"x")
    found = find_all_files(tmp_path, ".pt")
    assert set(found.keys()) == {"a", "sub/b"}


def test_load_data_from_item_missing_file_raises(device: torch.device) -> None:
    labels = pl.DataFrame(
        {
            "#file": ["only_file"],
            "onset": [Decimal("0.0")],
            "offset": [Decimal("0.1")],
        }
    )
    mapping: dict[str, Path] = {}  # missing the expected file

    def loader(_p: Path) -> torch.Tensor:
        return torch.zeros(10, 3)

    with pytest.raises(FileNotFoundError, match="missing"):
        load_data_from_item(mapping, labels, 50, loader, "#file", "onset", "offset", device)


def test_load_data_from_item_non_finite_raises(device: torch.device) -> None:
    labels = pl.DataFrame(
        {
            "#file": ["f1"],
            "onset": [Decimal("0.0")],
            "offset": [Decimal("0.1")],
        }
    )
    bad = torch.full((10, 3), float("nan"))

    def loader(_p: str) -> torch.Tensor:
        return bad

    with pytest.raises(NonFiniteError, match="f1"):
        load_data_from_item({"f1": "anything"}, labels, 50, loader, "#file", "onset", "offset", device)


def test_load_data_from_item_features_size_error(device: torch.device) -> None:
    labels = pl.DataFrame(
        {
            "#file": ["f1"],
            "onset": [Decimal("0.0")],
            "offset": [Decimal("10.0")],  # would slice into [0, 500[ at 50 Hz
        }
    )

    def loader(_p: str) -> torch.Tensor:
        return torch.zeros(5, 3)  # way too short

    with pytest.raises(FeaturesSizeError, match="f1"):
        load_data_from_item({"f1": "anything"}, labels, 50, loader, "#file", "onset", "offset", device)


def test_load_data_from_item_empty_features_error(device: torch.device) -> None:
    labels = pl.DataFrame(
        {
            "#file": ["f1", "f1"],
            "onset": [Decimal("0.0"), Decimal("0.1")],
            "offset": [Decimal("0.0001"), Decimal("0.2")],  # first window too short → start >= end
        }
    )

    def loader(_p: str) -> torch.Tensor:
        return torch.zeros(100, 3)

    with pytest.raises(EmptyFeaturesError):
        load_data_from_item({"f1": "anything"}, labels, 50, loader, "#file", "onset", "offset", device)


def test_load_data_from_item_with_times_dimension_error(tmp_path: Path, device: torch.device) -> None:
    features_path = tmp_path / "f1.pt"
    times_path = tmp_path / "f1_times.pt"
    torch.save(torch.zeros(10, 3), features_path)
    torch.save(torch.zeros(10, 2), times_path)  # 2D times — invalid
    labels = pl.DataFrame(
        {
            "#file": ["f1"],
            "onset": [Decimal("0.0")],
            "offset": [Decimal("0.1")],
        }
    )
    with pytest.raises(TimesArrayDimensionError):
        load_data_from_item_with_times(
            {"f1": features_path},
            {"f1": times_path},
            labels,
            torch.load,
            torch.load,
            "#file",
            "onset",
            "offset",
            device,
        )


def test_load_data_from_item_with_times_happy_path(tmp_path: Path, device: torch.device) -> None:
    features_path = tmp_path / "f1.pt"
    times_path = tmp_path / "f1_times.pt"
    torch.save(torch.arange(30, dtype=torch.float32).view(10, 3), features_path)
    torch.save(torch.linspace(0.0, 1.0, 10), times_path)
    labels = pl.DataFrame(
        {
            "#file": ["f1", "f1"],
            "onset": [Decimal("0.10"), Decimal("0.50")],
            "offset": [Decimal("0.40"), Decimal("0.90")],
        }
    )
    indices, data = load_data_from_item_with_times(
        {"f1": features_path},
        {"f1": times_path},
        labels,
        torch.load,
        torch.load,
        "#file",
        "onset",
        "offset",
        device,
    )
    assert set(indices.keys()) == {0, 1}
    for start, end in indices.values():
        assert end > start
    assert data.shape[1] == 3


def test_load_data_from_item_with_times_missing_file_raises(device: torch.device) -> None:
    labels = pl.DataFrame(
        {
            "#file": ["only_file"],
            "onset": [Decimal("0.0")],
            "offset": [Decimal("0.1")],
        }
    )

    def loader(_p: str) -> torch.Tensor:
        return torch.zeros(10, 3)

    with pytest.raises(FileNotFoundError, match="missing"):
        load_data_from_item_with_times({}, {}, labels, loader, loader, "#file", "onset", "offset", device)


def test_load_data_from_item_with_times_non_finite_raises(device: torch.device) -> None:
    labels = pl.DataFrame(
        {
            "#file": ["f1"],
            "onset": [Decimal("0.0")],
            "offset": [Decimal("0.1")],
        }
    )

    def feature_loader(_p: str) -> torch.Tensor:
        return torch.full((10, 3), float("nan"))

    def time_loader(_p: str) -> torch.Tensor:
        return torch.linspace(0.0, 1.0, 10)

    with pytest.raises(NonFiniteError, match="f1"):
        load_data_from_item_with_times(
            {"f1": "anything"},
            {"f1": "anything"},
            labels,
            feature_loader,
            time_loader,
            "#file",
            "onset",
            "offset",
            device,
        )


def test_load_data_from_item_with_times_frontiers_error(tmp_path: Path, device: torch.device) -> None:
    features_path = tmp_path / "f1.pt"
    times_path = tmp_path / "f1_times.pt"
    torch.save(torch.zeros(3, 3), features_path)
    torch.save(torch.tensor([0.5, 0.6, 0.7]), times_path)  # no times in [0, 0.1]
    labels = pl.DataFrame(
        {
            "#file": ["f1"],
            "onset": [Decimal("0.0")],
            "offset": [Decimal("0.1")],
        }
    )
    with pytest.raises(TimesArrayFrontiersError):
        load_data_from_item_with_times(
            {"f1": features_path},
            {"f1": times_path},
            labels,
            torch.load,
            torch.load,
            "#file",
            "onset",
            "offset",
            device,
        )


def test_load_data_from_item_with_times_selects_first_frame_only(tmp_path: Path, device: torch.device) -> None:
    features_path = tmp_path / "f1.pt"
    times_path = tmp_path / "f1_times.pt"
    torch.save(torch.arange(15, dtype=torch.float32).view(5, 3), features_path)
    torch.save(torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0]), times_path)
    labels = pl.DataFrame({"#file": ["f1"], "onset": [Decimal("0.0")], "offset": [Decimal("0.0")]})
    indices, data = load_data_from_item_with_times(
        {"f1": features_path}, {"f1": times_path}, labels, torch.load, torch.load, "#file", "onset", "offset", device
    )
    assert indices == {0: (0, 1)}
    assert data.cpu().tolist() == [[0.0, 1.0, 2.0]]  # exactly frame 0
