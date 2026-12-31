"""Tests for ``fastabx.loading``: item files, times, and the frames of the items."""

import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from fastabx.limits import Limits
from fastabx.loading import (
    EmptyFeaturesError,
    FeaturesSizeError,
    FrequencyTypeError,
    InvalidItemFileError,
    ItemColumns,
    NonFiniteError,
    SharedFrames,
    TimesArrayDimensionError,
    TimesArrayFrontiersError,
    decimal_frequency,
    find_all_files,
    item_frontiers,
    load_data_from_item,
    load_data_from_item_with_times,
    parse_times,
    read_labels,
)


def test_read_labels_item(tmp_path: Path) -> None:
    path = tmp_path / "data.item"
    path.write_text("#file onset offset phone\nf1 0.1 0.2 a\nf1 0.3 0.4 b\n")
    df = read_labels(path, ItemColumns())
    assert df.columns == ["#file", "onset", "offset", "phone"]
    assert df["onset"].dtype == pl.Decimal
    assert df["offset"].dtype == pl.Decimal


def test_read_labels_csv(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("#file,onset,offset,phone\nf1,0.1,0.2,a\n")
    df = read_labels(path, ItemColumns())
    assert df.columns == ["#file", "onset", "offset", "phone"]


def test_read_labels_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"#file": "f1", "onset": "0.1", "offset": "0.2", "phone": "a"}) + "\n")
    df = read_labels(path, ItemColumns())
    assert df.columns == ["#file", "onset", "offset", "phone"]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["0.1", "0.25"], [Decimal("0.10"), Decimal("0.25")]),
        (["0", "0"], [Decimal(0), Decimal(0)]),
        (["0.0", "-0", None], [Decimal(0), Decimal(0), None]),
        ([None, None], [None, None]),
    ],
)
def test_parse_times(values: list[str | None], expected: list[Decimal | None]) -> None:
    parsed = parse_times(pl.Series("onset", values, dtype=pl.String))
    assert parsed.dtype == pl.Decimal
    assert parsed.to_list() == expected


@pytest.mark.parametrize("value", ["1e-3", "5E-05", "+2.5e1", ".5e2"])
def test_parse_times_rejects_scientific_notation(value: str) -> None:
    with pytest.raises(InvalidItemFileError, match="scientific notation"):
        parse_times(pl.Series("onset", ["0.1", value]))


def test_read_labels_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "data.bogus"
    path.write_text("noop")
    with pytest.raises(InvalidItemFileError, match="not supported"):
        read_labels(path, ItemColumns())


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
    start, end = item_frontiers(10, ItemColumns())
    out = df.select(start, end)
    assert out["start"].to_list() == [1, 3]
    assert out["end"].to_list() == [3, 5]  # +1 vs floor because librilight bug is off by default


def test_librilight_bug_changes_frontiers(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pl.DataFrame(
        {
            "onset": [Decimal("0.1")],
            "offset": [Decimal("0.3")],
        }
    )

    monkeypatch.delenv("FASTABX_WITH_LIBRILIGHT_BUG", raising=False)
    _, end = item_frontiers(10, ItemColumns())
    end_default = df.select(end)["end"][0]

    monkeypatch.setenv("FASTABX_WITH_LIBRILIGHT_BUG", "1")
    _, end = item_frontiers(10, ItemColumns())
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
        load_data_from_item(mapping, labels, 50, loader, ItemColumns(), device)


def test_load_data_from_item_feature_maker_key_error_propagates(device: torch.device) -> None:
    labels = pl.DataFrame({"#file": ["f1"], "onset": [Decimal("0.0")], "offset": [Decimal("0.1")]})

    def loader(_p: Path) -> torch.Tensor:
        msg = "bug inside the feature maker"
        raise KeyError(msg)

    with pytest.raises(KeyError, match="bug inside the feature maker"):
        load_data_from_item({"f1": Path("f1.pt")}, labels, 50, loader, ItemColumns(), device)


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
        load_data_from_item({"f1": "anything"}, labels, 50, loader, ItemColumns(), device)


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
        load_data_from_item({"f1": "anything"}, labels, 50, loader, ItemColumns(), device)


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
        load_data_from_item({"f1": "anything"}, labels, 50, loader, ItemColumns(), device)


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
            ItemColumns(),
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
    accessor = load_data_from_item_with_times(
        {"f1": features_path},
        {"f1": times_path},
        labels,
        torch.load,
        torch.load,
        ItemColumns(),
        device,
    )
    assert set(accessor.indices) == {0, 1}
    for start, end in accessor.indices.values():
        assert end > start
    assert accessor.data.shape[1] == 3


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
        load_data_from_item_with_times({}, {}, labels, loader, loader, ItemColumns(), device)


def test_load_data_from_item_with_times_time_maker_key_error_propagates(device: torch.device) -> None:
    labels = pl.DataFrame({"#file": ["f1"], "onset": [Decimal("0.0")], "offset": [Decimal("0.1")]})

    def features(_p: str) -> torch.Tensor:
        return torch.zeros(10, 3)

    def times(_p: str) -> torch.Tensor:
        msg = "bug inside the time maker"
        raise KeyError(msg)

    paths = {"f1": "f1.pt"}
    with pytest.raises(KeyError, match="bug inside the time maker"):
        load_data_from_item_with_times(paths, paths, labels, features, times, ItemColumns(), device)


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
            ItemColumns(),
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
            ItemColumns(),
            device,
        )


def test_load_data_from_item_with_times_selects_first_frame_only(tmp_path: Path, device: torch.device) -> None:
    features_path = tmp_path / "f1.pt"
    times_path = tmp_path / "f1_times.pt"
    torch.save(torch.arange(15, dtype=torch.float32).view(5, 3), features_path)
    torch.save(torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0]), times_path)
    labels = pl.DataFrame({"#file": ["f1"], "onset": [Decimal("0.0")], "offset": [Decimal("0.0")]})
    accessor = load_data_from_item_with_times(
        {"f1": features_path}, {"f1": times_path}, labels, torch.load, torch.load, ItemColumns(), device
    )
    assert accessor.indices == {0: (0, 1)}
    assert accessor.data.cpu().tolist() == [[0.0, 1.0, 2.0]]  # exactly frame 0


def test_find_all_files_extension_is_a_suffix_with_a_dot(tmp_path: Path) -> None:
    (tmp_path / "a_features.pt").write_bytes(b"x")
    (tmp_path / "script").write_bytes(b"x")
    (tmp_path / "dir.pt").mkdir()
    assert set(find_all_files(tmp_path, "_features.pt")) == {"a"}
    assert set(find_all_files(tmp_path, ".pt")) == {"a_features"}  # The directory is not a feature file.
    with pytest.raises(ValueError, match=r"must contain a dot, such as '\.pt'"):
        find_all_files(tmp_path, "pt")


def _files_labels(lengths: list[int], rng: np.random.Generator) -> pl.DataFrame:
    """Items at 1 Hz, whose frames are ``[onset, offset[``, in an order that mixes the files."""
    rows = []
    for i, length in enumerate(lengths):
        for _ in range(4):
            start = int(rng.integers(0, length))
            end = int(rng.integers(start + 1, length + 1))
            rows.append((f"f{i}", Decimal(start), Decimal(end)))
    order = rng.permutation(len(rows))
    return pl.DataFrame([rows[i] for i in order], schema=["#file", "onset", "offset"], orient="row")


@pytest.mark.parametrize("block_bytes", [1, 100, 2**28])
@pytest.mark.parametrize("dtype", [None, torch.float64])
def test_items_do_not_depend_on_the_loading_blocks(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, block_bytes: int, dtype: torch.dtype | None
) -> None:
    monkeypatch.setattr(Limits, "loading_block_bytes", block_bytes)
    rng = np.random.default_rng(0)
    lengths = [5, 1, 12, 7, 3, 3, 20, 2]
    files = {f"f{i}": torch.from_numpy(rng.standard_normal((n, 3))).float() for i, n in enumerate(lengths)}
    if dtype is not None:  # Files of different dtypes are allowed when they are converted.
        files["f3"] = files["f3"].double()
        files["f6"] = (files["f6"] * 10).long()
    labels = _files_labels(lengths, rng)
    buffer = torch.empty(20, 3)

    def feature_maker(name: str) -> torch.Tensor:
        """Reuse the same memory for every file, which must therefore be copied before the next one."""
        if files[name].dtype != buffer.dtype:
            return files[name]
        view = buffer[: len(files[name])]
        view.copy_(files[name])
        return view

    accessor = load_data_from_item(
        {name: name for name in files}, labels, 1, feature_maker, ItemColumns(), device, dtype=dtype
    )
    assert accessor.data.device.type == device.type
    assert accessor.data.dtype == (dtype or torch.float32)
    covered = {(name, t) for name, onset, offset in labels.iter_rows() for t in range(int(onset), int(offset))}
    assert len(accessor.data) == len(covered)  # Frames are stored once, even if they belong to several items.
    for i, (name, onset, offset) in enumerate(labels.iter_rows()):
        assert torch.equal(accessor[i].cpu(), files[name][int(onset) : int(offset)].to(accessor.data.dtype))


@pytest.mark.parametrize("block_bytes", [1, 2**28])
def test_non_finite_file_is_named_among_the_files_of_its_block(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, block_bytes: int
) -> None:
    monkeypatch.setattr(Limits, "loading_block_bytes", block_bytes)
    files = {f"f{i}": torch.zeros(4, 2, dtype=torch.float64) for i in range(4)}
    labels = pl.DataFrame({"#file": list(files), "onset": [Decimal(0)] * 4, "offset": [Decimal(1)] * 4})
    mapping = {name: name for name in files}

    def load(dtype: torch.dtype | None) -> None:
        load_data_from_item(mapping, labels, 1, files.__getitem__, ItemColumns(), device, dtype=dtype)

    files["f2"][3, 1] = 1e300  # Only overflows once converted, and outside of the items.
    load(None)
    with pytest.raises(NonFiniteError, match="f2"):
        load(torch.float32)
    files["f1"][3, 0] = float("inf")
    with pytest.raises(NonFiniteError, match="f1"):
        load(None)


@given(
    st.lists(st.tuples(st.integers(0, 3), st.integers(0, 12), st.integers(1, 6)), min_size=1, max_size=20).map(sorted)
)
def test_shared_frames_cover_each_item_once(items: list[tuple[int, int, int]]) -> None:
    """The runs are the covered frames of each file, in order, and each item is found where it is expected."""
    present = sorted({file for file, _, _ in items})
    files = np.array([present.index(file) for file, _, _ in items])
    starts = np.array([start for _, start, _ in items])
    ends = starts + np.array([length for _, _, length in items])
    frames = SharedFrames.from_items(files, starts, ends)
    run_files = np.repeat(np.arange(len(present)), frames.per_file)
    stored = [(f, t) for f, s, e in zip(run_files, frames.starts, frames.ends, strict=True) for t in range(s, e)]
    covered = {(f, t) for f, s, e in zip(files, starts, ends, strict=True) for t in range(s, e)}
    assert stored == sorted(covered)
    for f, s, e, at in zip(files, starts, ends, frames.item_starts, strict=True):
        assert stored[at : at + e - s] == [(f, t) for t in range(s, e)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_loaded_features_have_no_additional_column(device: torch.device, dtype: torch.dtype) -> None:
    """The three items share some frames, which are stored once, with nothing else."""
    features = torch.arange(24, dtype=dtype).view(8, 3)
    labels = pl.DataFrame({"#file": ["f"] * 3, "onset": map(Decimal, (2, 0, 1)), "offset": map(Decimal, (6, 3, 4))})
    accessor = load_data_from_item({"f": features}, labels, 1, lambda x: x, ItemColumns(), device)
    assert accessor.data.untyped_storage().nbytes() == accessor.data.numel() * accessor.data.element_size()
    assert torch.equal(accessor.data.cpu(), features[: accessor.data.size(0)])
