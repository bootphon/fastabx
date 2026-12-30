"""Tests for ``fastabx.dataset`` — constructors, accessors, and on-disk I/O paths."""

import copy
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from fastabx import Dataset, PooledDataset
from fastabx.accessor import Batch, InMemoryAccessor, normalize_with_singularity
from fastabx.dataset import (
    EmptyFeaturesError,
    FeaturesSizeError,
    FrequencyTypeError,
    InvalidItemFileError,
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
from fastabx.utils import resolve_device
from fastabx.verify import InvalidFeatureDtypeError
from tests.conftest import accessor_data


def test_batch_repr() -> None:
    b = Batch(torch.zeros(2, 3, 4), torch.tensor([3, 2], dtype=torch.int32))
    rep = repr(b)
    assert "Batch" in rep
    assert "shape" in rep


def test_from_dataframe_mapping_basic() -> None:
    ds = Dataset.from_dataframe(
        {"x0": [1.0, 2.0, 3.0], "x1": [0.5, 0.5, 0.5], "phone": ["a", "b", "c"]},
        feature_columns=["x0", "x1"],
    )
    assert ds.labels.columns == ["phone"]
    assert accessor_data(ds).shape == (3, 2)
    assert len(ds.accessor) == 3


def test_from_dataframe_iterable_of_dicts_basic() -> None:
    ds = Dataset.from_dataframe(
        [{"x0": 1.0, "x1": 2.0, "phone": "a"}, {"x0": 3.0, "x1": 4.0, "phone": "b"}],
        feature_columns=["x0", "x1"],
    )
    assert len(ds.accessor) == 2


def test_from_dataframe_csv_path(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("x0,x1,phone\n1,2,a\n3,4,b\n")
    ds = Dataset.from_dataframe(path, feature_columns=["x0", "x1"])
    assert len(ds.accessor) == 2
    assert ds.labels.columns == ["phone"]


def test_from_dataframe_csv_labels_read_as_strings(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("x0,speaker\n1.5,01\n2.5,1\n")
    ds = Dataset.from_dataframe(path, feature_columns="x0", device="cpu")
    assert ds.labels["speaker"].to_list() == ["01", "1"]
    assert accessor_data(ds).dtype == torch.float64


def test_from_dataframe_pandas_basic() -> None:
    pd = pytest.importorskip("pandas")
    # All columns are simple numpy-backed dtypes so polars doesn't require pyarrow.
    pdf = pd.DataFrame({"x0": [1.0, 2.0], "x1": [3.0, 4.0], "phone_id": [0, 1]})
    ds = Dataset.from_dataframe(pdf, feature_columns=["x0", "x1"])
    assert len(ds.accessor) == 2
    assert ds.labels.columns == ["phone_id"]


def test_from_dataframe_invalid_source_raises() -> None:
    with pytest.raises(TypeError, match="not valid"):
        Dataset.from_dataframe(42, feature_columns=["x0"])  # ty: ignore[invalid-argument-type]


def test_from_dataframe_preserves_integer_units() -> None:
    # Discrete unit ids must keep an integer dtype: float32 would collapse 2**24 + 1 onto 2**24.
    ds = Dataset.from_dataframe(
        {"unit": [2**24 + 1, 2**24], "phone": ["a", "b"]},
        feature_columns="unit",
    )
    assert not accessor_data(ds).dtype.is_floating_point
    assert accessor_data(ds)[0].item() != accessor_data(ds)[1].item()


def test_from_dataframe_preserves_float_features() -> None:
    ds = Dataset.from_dataframe({"x0": [1.0, 2.0], "phone": ["a", "b"]}, feature_columns="x0")
    assert accessor_data(ds).dtype is torch.float64


def test_from_numpy_polars_labels() -> None:
    features = np.arange(6, dtype=np.float32).reshape(3, 2)
    labels = pl.DataFrame({"phone": ["a", "b", "c"]})
    ds = Dataset.from_numpy(features, labels)
    assert ds.labels.columns == ["phone"]
    assert len(ds.accessor) == 3


def test_from_numpy_pandas_labels() -> None:
    pd = pytest.importorskip("pandas")
    features = np.arange(6, dtype=np.float32).reshape(3, 2)
    labels = pd.DataFrame({"phone_id": [0, 1, 2]})  # numpy-backed dtype — no pyarrow needed
    ds = Dataset.from_numpy(features, labels)
    assert ds.labels.columns == ["phone_id"]
    assert len(ds.accessor) == 3


def test_from_numpy_length_mismatch_raises() -> None:
    features = np.zeros((3, 2), dtype=np.float32)
    labels = {"phone": ["a", "b"]}
    with pytest.raises(ValueError, match="same length"):
        Dataset.from_numpy(features, labels)


def test_from_numpy_accepts_any_label_name() -> None:
    """The features never go through named columns, so no label name can collide with them."""
    features = np.arange(6, dtype=np.float32).reshape(2, 3)
    dataset = Dataset.from_numpy(features, {"column_1": ["a", "b"]}, device="cpu")
    assert dataset.labels.columns == ["column_1"]
    torch.testing.assert_close(accessor_data(dataset), torch.from_numpy(features))


def test_from_numpy_copies_the_features() -> None:
    features = np.zeros((2, 3), dtype=np.float32)
    dataset = Dataset.from_numpy(features, {"phone": ["a", "b"]}, device="cpu")
    features[0, 0] = 1
    assert accessor_data(dataset)[0, 0] == 0


def test_resolve_device() -> None:
    assert resolve_device(None) == (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")
    assert resolve_device("cuda:1") == torch.device("cuda:1")


def test_default_device_is_the_device_of_the_run(device: torch.device) -> None:
    """Without an explicit device, the constructors store the features on the device the tests are running on."""
    dataset = Dataset.from_numpy(np.zeros((2, 1), dtype=np.float32), {"phone": ["a", "b"]})
    assert dataset.accessor.device == device
    assert accessor_data(dataset).device.type == device.type


def test_dataset_constructors_honour_device() -> None:
    """An explicit device overrides the default, and reaches both the data and the accessor."""
    features = np.arange(12, dtype=np.float32).reshape(6, 2)
    labels = {"phone": ["a", "b", "c", "a", "b", "c"]}
    dataset = Dataset.from_numpy(features, labels, device="cpu")
    assert dataset.accessor.device == torch.device("cpu")
    assert accessor_data(dataset).device.type == "cpu"
    assert dataset.accessor.batched([0, 1]).data.device.type == "cpu"

    df = pl.DataFrame({"phone": ["a", "b"], "x": [0.0, 1.0], "y": [1.0, 0.0]})
    from_df = Dataset.from_dataframe(df, ["x", "y"], device=torch.device("cpu"))
    assert from_df.accessor.device == torch.device("cpu")


def test_in_memory_accessor_iter_and_getitem(device: torch.device) -> None:
    data = torch.arange(20, dtype=torch.float32).view(10, 2)
    indices = {i: (i, i + 1) for i in range(10)}
    acc = InMemoryAccessor(indices, data, device)
    assert len(acc) == 10
    items = list(acc)
    assert len(items) == 10
    assert torch.equal(items[0], data[0:1].to(device))
    with pytest.raises(IndexError):
        _ = acc[42]
    rep = repr(acc)
    assert "InMemoryAccessor" in rep


def test_in_memory_accessor_lengths_and_batched(device: torch.device) -> None:
    # Build variable-length entries.
    lengths = [2, 3, 1, 4]
    cursor = 0
    indices = {}
    for i, length in enumerate(lengths):
        indices[i] = (cursor, cursor + length)
        cursor += length
    data = torch.arange(cursor * 2, dtype=torch.float32).view(cursor, 2)
    acc = InMemoryAccessor(indices, data, device)
    assert list(acc.lengths([0, 1, 2, 3])) == lengths
    batch = acc.batched([0, 1])
    assert batch.data.shape == (2, 3, 2)  # padded to max length
    # Padded entries beyond actual size are zero.
    assert torch.equal(batch.data[0, 2], torch.zeros(2, device=device))


def test_dataset_normalize_is_idempotent() -> None:
    """Calling ``normalize_()`` twice must not double-append the singularity border."""
    rng = np.random.default_rng(0)
    features = rng.standard_normal((6, 3)).astype(np.float32)
    dataset = Dataset.from_numpy(features, {"phone": ["a", "b"] * 3})
    assert not dataset.accessor.is_normalized
    dataset.normalize_()
    assert dataset.accessor.is_normalized
    width_after_first = accessor_data(dataset).shape[1]
    data_after_first = accessor_data(dataset).clone()
    dataset.normalize_()
    assert accessor_data(dataset).shape[1] == width_after_first
    torch.testing.assert_close(accessor_data(dataset), data_after_first)


def test_normalize_with_singularity_basic_case() -> None:
    x = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    out = normalize_with_singularity(x.clone())
    # Width grows by 1; first row normalised to unit; second row is the singularity.
    assert out.shape == (2, 3)
    torch.testing.assert_close(out[0, 0].item(), 0.6)
    torch.testing.assert_close(out[0, 1].item(), 0.8)
    assert out[0, 2].item() == 0
    # Zero frames become the unit vector along the appended dimension.
    assert torch.equal(out[1], torch.tensor([0.0, 0.0, 1.0]))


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


def test_from_item_with_every_onset_at_zero(tmp_path: Path) -> None:
    features = tmp_path / "features"
    features.mkdir()
    for name in ("f1", "f2"):
        torch.save(torch.randn(10, 3), features / f"{name}.pt")
    item = tmp_path / "data.item"
    item.write_text("#file onset offset phone\nf1 0 0.1 a\nf2 0 0.12 b\n")
    ds = Dataset.from_item(item, features, 50, device="cpu", progress=False)
    assert ds.labels["onset"].to_list() == [Decimal(0), Decimal(0)]
    assert [len(x) for x in ds.accessor] == [5, 6]


def test_default_loaders_map_onto_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Files saved from a GPU must load on a CPU-only machine: the default loaders pass ``map_location="cpu"``."""
    for root in ("features", "times"):
        (tmp_path / root).mkdir()
    torch.save(torch.randn(10, 3), tmp_path / "features" / "f1.pt")
    torch.save(torch.arange(10, dtype=torch.float64) / 50, tmp_path / "times" / "f1.pt")
    item = tmp_path / "data.item"
    item.write_text("#file onset offset phone\nf1 0 0.1 a\n")
    load, locations = torch.load, []

    def spy(path: Path, **kwargs: object) -> torch.Tensor:
        locations.append(kwargs.get("map_location"))
        return load(path, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(torch, "load", spy)
    Dataset.from_item(item, tmp_path / "features", 50, device="cpu", progress=False)
    Dataset.from_item_with_times(item, tmp_path / "features", tmp_path / "times", device="cpu", progress=False)
    assert locations == ["cpu"] * 3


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


def test_load_data_from_item_feature_maker_key_error_propagates(device: torch.device) -> None:
    labels = pl.DataFrame({"#file": ["f1"], "onset": [Decimal("0.0")], "offset": [Decimal("0.1")]})

    def loader(_p: Path) -> torch.Tensor:
        msg = "bug inside the feature maker"
        raise KeyError(msg)

    with pytest.raises(KeyError, match="bug inside the feature maker"):
        load_data_from_item({"f1": Path("f1.pt")}, labels, 50, loader, "#file", "onset", "offset", device)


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


def test_from_item_with_times_end_to_end(tmp_path: Path) -> None:
    item = tmp_path / "data.item"
    item.write_text("#file onset offset phone\nf1 0.10 0.40 a\nf1 0.50 0.90 b\n")
    feats_dir = tmp_path / "feats"
    times_dir = tmp_path / "times"
    feats_dir.mkdir()
    times_dir.mkdir()
    torch.save(torch.arange(30, dtype=torch.float32).view(10, 3), feats_dir / "f1.pt")
    torch.save(torch.linspace(0.0, 1.0, 10), times_dir / "f1.pt")
    ds = Dataset.from_item_with_times(item, feats_dir, times_dir)
    assert ds.labels.height == 2
    assert accessor_data(ds).shape[1] == 3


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


def test_load_data_from_item_with_times_time_maker_key_error_propagates(device: torch.device) -> None:
    labels = pl.DataFrame({"#file": ["f1"], "onset": [Decimal("0.0")], "offset": [Decimal("0.1")]})

    def features(_p: str) -> torch.Tensor:
        return torch.zeros(10, 3)

    def times(_p: str) -> torch.Tensor:
        msg = "bug inside the time maker"
        raise KeyError(msg)

    paths = {"f1": "f1.pt"}
    with pytest.raises(KeyError, match="bug inside the time maker"):
        load_data_from_item_with_times(paths, paths, labels, features, times, "#file", "onset", "offset", device)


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


def test_from_item_end_to_end(tmp_path: Path) -> None:
    item = tmp_path / "data.item"
    item.write_text("#file onset offset phone speaker\nf1 0.00 0.10 a s1\nf1 0.10 0.20 b s1\nf2 0.00 0.10 a s2\n")
    feats_dir = tmp_path / "feats"
    feats_dir.mkdir()
    torch.save(torch.arange(60, dtype=torch.float32).view(20, 3), feats_dir / "f1.pt")
    torch.save(torch.arange(60, 90, dtype=torch.float32).view(10, 3), feats_dir / "f2.pt")
    ds = Dataset.from_item(item, feats_dir, frequency=50)
    assert ds.labels.height == 3
    assert accessor_data(ds).shape[1] == 3


def test_dataset_repr_contains_labels_and_accessor() -> None:
    ds = Dataset.from_dataframe({"x0": [1.0, 2.0], "phone": ["a", "b"]}, feature_columns="x0")
    rep = repr(ds)
    assert "labels" in rep
    assert "accessor" in rep
    assert "InMemoryAccessor" in rep


def test_from_item_and_units(tmp_path: Path) -> None:
    item = tmp_path / "data.item"
    item.write_text("#file onset offset phone\nf1 0.00 0.10 a\nf1 0.10 0.20 b\n")
    units_path = tmp_path / "units.jsonl"
    units_path.write_text(json.dumps({"audio": "f1.wav", "units": list(range(20))}) + "\n")
    ds = Dataset.from_item_and_units(item, units_path, frequency=50)
    assert ds.labels.height == 2
    # The unit tensor is unsqueezed to add a feature dim of 1.
    assert accessor_data(ds).shape[1] == 1


def test_from_item_progress_flag_silences_the_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``progress=False`` hides the "Building dataset" bar, and ``TQDM_DISABLE`` hides it regardless."""
    features = tmp_path / "feats"
    features.mkdir()
    torch.save(torch.zeros(50, 3), features / "f1.pt")
    item = tmp_path / "x.item"
    item.write_text("#file onset offset #phone\nf1 0.10 0.30 a\n")
    monkeypatch.delenv("TQDM_DISABLE", raising=False)

    Dataset.from_item(item, features, 50, progress=False)
    assert "Building dataset" not in capsys.readouterr().err

    Dataset.from_item(item, features, 50, progress=True)
    assert "Building dataset" in capsys.readouterr().err

    monkeypatch.setenv("TQDM_DISABLE", "1")
    Dataset.from_item(item, features, 50, progress=True)
    assert "Building dataset" not in capsys.readouterr().err


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 1e100])
@pytest.mark.parametrize("constructor", ["numpy", "dataframe"])
def test_tabular_non_finite_features_rejected(value: float, constructor: str) -> None:
    """Reject non-finite values, including overflow during conversion to float32."""
    if constructor == "numpy":
        with pytest.raises(NonFiniteError, match="tabular input"):
            Dataset.from_numpy([[0.0], [value]], {"phone": ["a", "b"]}, dtype=torch.float32)
    else:
        with pytest.raises(NonFiniteError, match="tabular input"):
            Dataset.from_dataframe({"feature": [0.0, value], "phone": ["a", "b"]}, "feature", dtype=torch.float32)


def test_find_all_files_extension_is_a_suffix_with_a_dot(tmp_path: Path) -> None:
    (tmp_path / "a_features.pt").write_bytes(b"x")
    (tmp_path / "script").write_bytes(b"x")
    (tmp_path / "dir.pt").mkdir()
    assert set(find_all_files(tmp_path, "_features.pt")) == {"a"}
    assert set(find_all_files(tmp_path, ".pt")) == {"a_features"}  # The directory is not a feature file.
    with pytest.raises(ValueError, match=r"must contain a dot, such as '\.pt'"):
        find_all_files(tmp_path, "pt")


def test_from_item_and_units_matches_base_names(tmp_path: Path) -> None:
    item = tmp_path / "data.item"
    item.write_text("#file onset offset phone\nf1 0.00 0.10 a\nf2 0.00 0.10 b\n")
    units = tmp_path / "units.jsonl"
    lines = [{"audio": "/data/dev/f1.flac", "units": [1] * 10}, {"audio": "C:\\data\\dev\\f2.wav", "units": [2] * 10}]
    units.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    dataset = Dataset.from_item_and_units(item, units, 50, device="cpu", progress=False)
    assert accessor_data(dataset)[:, 0].tolist() == [1] * 5 + [2] * 5


def test_from_item_and_units_lists_duplicates(tmp_path: Path) -> None:
    item = tmp_path / "data.item"
    item.write_text("#file onset offset phone\nf 0.0 0.1 a\n")
    units = tmp_path / "units.jsonl"
    units.write_text(
        '{"audio":"a/f.wav","units":[1]}\n{"audio":"b/f.wav","units":[2]}\n{"audio":"g.wav","units":[3]}\n'
    )
    with pytest.raises(InvalidItemFileError, match=r"\['f'\]"):
        Dataset.from_item_and_units(item, units, 50, progress=False)


def test_constructors_return_the_subclass_they_are_called_on() -> None:
    class LabelledDataset(Dataset):
        pass

    dataset = LabelledDataset.from_numpy(np.zeros((2, 1), dtype=np.float32), {"phone": ["a", "b"]}, device="cpu")
    assert type(dataset) is LabelledDataset
    # PooledDataset has a required `pooling` field, so it cannot be built from raw features by mistake.
    with pytest.raises(TypeError, match="pooling"):
        PooledDataset.from_numpy(np.zeros((2, 1), dtype=np.float32), {"phone": ["a", "b"]}, device="cpu")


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
    monkeypatch.setattr("fastabx.dataset.LOADING_BLOCK_BYTES", block_bytes)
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
        {name: name for name in files}, labels, 1, feature_maker, "#file", "onset", "offset", device, dtype=dtype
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
    monkeypatch.setattr("fastabx.dataset.LOADING_BLOCK_BYTES", block_bytes)
    files = {f"f{i}": torch.zeros(4, 2, dtype=torch.float64) for i in range(4)}
    labels = pl.DataFrame({"#file": list(files), "onset": [Decimal(0)] * 4, "offset": [Decimal(1)] * 4})
    mapping = {name: name for name in files}

    def load(dtype: torch.dtype | None) -> None:
        load_data_from_item(mapping, labels, 1, files.__getitem__, "#file", "onset", "offset", device, dtype=dtype)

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


def _overlapping_accessor(device: torch.device, dtype: torch.dtype = torch.float32) -> InMemoryAccessor:
    """Three items sharing some frames, one of which is null."""
    features = torch.arange(24, dtype=dtype).view(8, 3)
    labels = pl.DataFrame({"#file": ["f"] * 3, "onset": map(Decimal, (2, 0, 1)), "offset": map(Decimal, (6, 3, 4))})
    features[2] = 0
    return load_data_from_item({"f": features}, labels, 1, lambda x: x, "#file", "onset", "offset", device)


def test_loaded_features_are_normalized_in_place(device: torch.device) -> None:
    accessor = _overlapping_accessor(device)
    before = accessor.data
    pointer, expected = before.data_ptr(), normalize_with_singularity(before.clone())
    accessor.normalize_()
    assert accessor.data.data_ptr() == pointer
    assert torch.equal(accessor.data, expected)
    accessor.normalize_()
    assert torch.equal(accessor.data, expected)


@pytest.mark.parametrize("kind", ["reassigned", "copied"])
def test_normalization_follows_the_current_features(device: torch.device, kind: str) -> None:
    """Features replaced after loading are the ones that get normalized, not those that were loaded."""
    accessor = _overlapping_accessor(device)
    if kind == "reassigned":
        accessor.data = torch.add(accessor.data, 1)
    else:
        accessor = copy.deepcopy(accessor)
        accessor.data[0] = 5
    expected = normalize_with_singularity(accessor.data.clone())
    accessor.normalize_()
    assert torch.equal(accessor.data, expected)


def test_no_additional_column_for_discrete_units(device: torch.device) -> None:
    accessor = _overlapping_accessor(device, torch.int64)
    assert accessor.data.is_contiguous()
    with pytest.raises(InvalidFeatureDtypeError):
        accessor.normalize_()
