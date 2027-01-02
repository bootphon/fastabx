# ruff: file-ignore[import-outside-top-level]
"""Benchmark scoring and loading: wall time, peak memory, and the resulting score.

    uv run scripts/benchmark.py                                   # every synthetic scenario, as a table
    uv run scripts/benchmark.py --device cuda --json out.json     # on GPU, and save the results
    uv run scripts/benchmark.py --only pooled-full dtw-full
    uv run scripts/benchmark.py --zerospeech path/to/file.item path/to/features   # on real data

Each scenario runs in its own process, to measure its memory in isolation. The score is reported too, to check that
an optimisation leaves the results unchanged. For the scenarios that only load or pool, it is a sum of features.

To benchmark something else, such as another version of fastabx, call ``run`` with the Python command of another
environment. A new scenario is a function added to ``SCENARIOS``: it prepares the data, and returns the function to
measure. The scenarios import fastabx themselves, so that an environment only needs what its scenario uses.
"""

import argparse
import json
import os
import platform
import resource
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import torch

if TYPE_CHECKING:
    from fastabx import Constraints, Dataset, InMemoryAccessor, Subsampler

SEED = 0


def synthetic(
    *,
    speakers: int,
    phones: int,
    items_per_speaker: int,
    dim: int,
    max_len: int,
) -> tuple[list[dict[str, str]], list[np.ndarray]]:
    """Labels and variable-length features, where each phone has its own mean so the ABX is not at chance."""
    rng = np.random.default_rng(SEED)
    centers = rng.standard_normal((phones, dim)).astype(np.float32)
    rows, features = [], []
    for speaker in range(speakers):
        offset = 0.5 * rng.standard_normal(dim).astype(np.float32)
        for _ in range(items_per_speaker):
            phone = int(rng.integers(phones))
            length = int(rng.integers(max(2, max_len // 4), max_len + 1))
            noise = rng.standard_normal((length, dim)).astype(np.float32)
            features.append(centers[phone] + offset + 6.0 * noise)
            rows.append(
                {
                    "phone": f"p{phone}",
                    "prev": f"p{rng.integers(phones)}",
                    "next": f"p{rng.integers(phones)}",
                    "speaker": f"s{speaker}",
                    "rec": f"r{rng.integers(4)}",
                }
            )
    return rows, features


def in_memory(labels: list[dict[str, str]], features: list[np.ndarray]) -> "Dataset":
    """Build a dataset directly from the per-item arrays, on the GPU if it is visible."""
    import polars as pl

    from fastabx import Dataset, InMemoryAccessor

    lengths = np.array([len(f) for f in features])
    ends = np.cumsum(lengths)
    indices = {i: (int(end - length), int(end)) for i, (end, length) in enumerate(zip(ends, lengths, strict=True))}
    data = torch.from_numpy(np.concatenate(features))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return Dataset(pl.DataFrame(labels), InMemoryAccessor(indices, data, device))


def items(dataset: "Dataset") -> "InMemoryAccessor":
    """Return the accessor of a dataset, which here can always be indexed and iterated over."""
    return cast("InMemoryAccessor", dataset.accessor)


def score(
    dataset: "Dataset",
    *,
    on: str,
    by: list[str] | None = None,
    across: list[str] | None = None,
    subsampler: "Subsampler | None" = None,
    constraints: "Constraints | None" = None,
    levels: list[tuple[str, ...] | str] | None = None,
) -> Callable[[], float]:
    """Return a closure scoring a task on ``dataset`` with the angular distance."""
    from fastabx import Score, Task

    def run() -> float:
        task = Task(dataset, on=on, by=by, across=across, subsampler=subsampler)
        result = Score(task, "angular", constraints=constraints, progress=False)
        return result.collapse(levels=levels) if levels else result.collapse(weighted=True)

    return run


def scenario_within_subsampled() -> Callable[[], float]:
    """ZeroSpeech-like within-speaker, within-context task, subsampled: many small groups with DTW."""
    from fastabx import Subsampler

    labels, features = synthetic(speakers=8, phones=12, items_per_speaker=1500, dim=64, max_len=16)
    return score(
        in_memory(labels, features),
        on="phone",
        by=["prev", "next", "speaker"],
        subsampler=Subsampler(10, None),
        levels=[("next", "prev"), "speaker"],
    )


def scenario_across_subsampled() -> Callable[[], float]:
    """ZeroSpeech-like across-speaker, any-context task, subsampled: tiny groups with DTW."""
    from fastabx import Subsampler

    labels, features = synthetic(speakers=6, phones=10, items_per_speaker=300, dim=64, max_len=16)
    return score(
        in_memory(labels, features),
        on="phone",
        across=["speaker"],
        subsampler=Subsampler(10, 5),
        levels=["speaker"],
    )


def scenario_dtw_full() -> Callable[[], float]:
    """No subsampling and long sequences: few, large groups whose frame lattice is large."""
    labels, features = synthetic(speakers=2, phones=4, items_per_speaker=1200, dim=32, max_len=30)
    return score(in_memory(labels, features), on="phone", by=["speaker"])


def scenario_pooled_full() -> Callable[[], float]:
    """Pooled features and no subsampling: large groups, dominated by the win/tie counting."""
    from fastabx import pool_dataset

    labels, features = synthetic(speakers=2, phones=4, items_per_speaker=2500, dim=32, max_len=8)
    pooled = pool_dataset(in_memory(labels, features), "mean")
    return score(pooled, on="phone", by=["speaker"])


def scenario_constrained() -> Callable[[], float]:
    """Pooled features, no subsampling, and a constraint on another label."""
    from fastabx import constraints_all_different, pool_dataset

    labels, features = synthetic(speakers=2, phones=4, items_per_speaker=1200, dim=32, max_len=8)
    pooled = pool_dataset(in_memory(labels, features), "mean")
    return score(pooled, on="phone", by=["speaker"], constraints=constraints_all_different("rec"))


def scenario_pool() -> Callable[[], float]:
    """Mean and hamming pooling of many short items."""
    from fastabx import pool_dataset

    labels, features = synthetic(speakers=8, phones=12, items_per_speaker=5000, dim=64, max_len=16)
    dataset = in_memory(labels, features)

    def run() -> float:
        mean, hamming = pool_dataset(dataset, "mean"), pool_dataset(dataset, "hamming")
        return float(sum(x.sum() for x in items(mean)) + sum(x.sum() for x in items(hamming)))

    return run


def scenario_from_numpy() -> Callable[[], float]:
    """Tabular construction from a large 2D array."""
    from fastabx import Dataset

    rng = np.random.default_rng(SEED)
    features = rng.standard_normal((200_000, 256)).astype(np.float32)
    labels = {"phone": [f"p{i % 10}" for i in range(len(features))]}

    def run() -> float:
        dataset = Dataset.from_numpy(features, labels)
        return float(items(dataset)[len(features) - 1].sum())

    return run


def _write_item(root: Path, labels: list[dict[str, str]], features: list[np.ndarray], *, frequency: int) -> Path:
    """Write the items into files of 40 tokens each, one after the other, plus an item file."""
    import polars as pl

    rows, per_file = [], 40
    for start in range(0, len(features), per_file):
        chunk = features[start : start + per_file]
        torch.save(torch.from_numpy(np.concatenate(chunk)), root / f"f{start}.pt")
        times = (torch.arange(sum(len(f) for f in chunk), dtype=torch.float64) + 0.5) / frequency
        torch.save(times, root / "times" / f"f{start}.pt")
        cursor = 0
        for i, feats in enumerate(chunk):
            onset, offset = cursor / frequency, (cursor + len(feats) - 1) / frequency
            rows.append({"#file": f"f{start}", "onset": f"{onset:.4f}", "offset": f"{offset:.4f}"} | labels[start + i])
            cursor += len(feats)
    item = root / "data.csv"
    pl.DataFrame(rows).write_csv(item)
    return item


def scenario_from_item() -> Callable[[], float]:
    """Load from feature files and an item file, with a frequency."""
    from fastabx import Dataset

    labels, features = synthetic(speakers=8, phones=12, items_per_speaker=4000, dim=128, max_len=16)
    root = Path(tempfile.mkdtemp())
    (root / "times").mkdir()
    item = _write_item(root, labels, features, frequency=100)

    def run() -> float:
        dataset = Dataset.from_item(item, root, 100, progress=False)
        return float(items(dataset)[0].sum())

    return run


def scenario_from_item_with_times() -> Callable[[], float]:
    """Load from feature files, timestamp files and an item file."""
    from fastabx import Dataset

    labels, features = synthetic(speakers=8, phones=12, items_per_speaker=4000, dim=128, max_len=16)
    root = Path(tempfile.mkdtemp())
    (root / "times").mkdir()
    item = _write_item(root, labels, features, frequency=100)

    def run() -> float:
        dataset = Dataset.from_item_with_times(item, root, root / "times", progress=False)
        return float(items(dataset)[0].sum())

    return run


def scenario_zerospeech(  # The arguments of the oldest versions of fastabx
    item: str,
    features: str,
    *,
    speaker: Literal["within", "across"] = "within",
    context: Literal["within", "any"] = "within",
    max_size_group: int | None = 10,
    max_x_across: int | None = 5,
) -> Callable[[], float]:
    """Run the ZeroSpeech ABX on real data, loading included."""
    from fastabx import zerospeech_abx

    return lambda: zerospeech_abx(
        item,
        features,  # By position: the name of this argument changed after 0.1.0
        speaker=speaker,
        context=context,
        distance="angular",
        frequency=50,
        max_size_group=max_size_group,
        max_x_across=max_x_across,
        seed=SEED,
    )


SYNTHETIC: dict[str, Callable[..., Callable[[], float]]] = {
    "within-subsampled": scenario_within_subsampled,
    "across-subsampled": scenario_across_subsampled,
    "dtw-full": scenario_dtw_full,
    "pooled-full": scenario_pooled_full,
    "constrained": scenario_constrained,
    "pool": scenario_pool,
    "from-numpy": scenario_from_numpy,
    "from-item": scenario_from_item,
    "from-item-with-times": scenario_from_item_with_times,
}
SCENARIOS = SYNTHETIC | {"zerospeech": scenario_zerospeech}


def rss(field: str) -> int:
    """Resident memory of this process in bytes: the current one (``VmRSS``), or its peak (``VmHWM``)."""
    if sys.platform != "linux":  # Only the peak is available, in bytes on macOS
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines())
    return int(status[field].split()[0]) * 1024


def measure(scenario: str, params: dict[str, Any], device: str, timeout: int) -> dict[str, Any]:
    """Prepare a scenario, then run it once in this process. Only its run is measured."""
    cuda = device == "cuda"
    if cuda != torch.cuda.is_available():
        sys.exit(f"Expected to run on {device}, but CUDA is {'not ' * cuda}available")
    torch.manual_seed(SEED)
    compute = SCENARIOS[scenario](**params)
    if cuda:
        torch.zeros(1, device="cuda")  # Do not time the initialization of CUDA
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    if sys.platform == "linux":
        Path("/proc/self/clear_refs").write_text("5", encoding="utf-8")  # Reset the peak of the resident memory
    before = rss("VmRSS")
    signal.alarm(timeout)  # Kills this process
    start = time.perf_counter()
    score = compute()
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    signal.alarm(0)
    peak = rss("VmHWM")
    return {
        "score": score,
        "seconds": seconds,
        "gpu_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
        "gpu_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None,
        "cpu_rss_bytes": peak,
        "cpu_added_bytes": peak - before,
        "device": device,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "node": platform.node().split(".")[0],
        "cpus": len(os.sched_getaffinity(0)) if sys.platform == "linux" else os.cpu_count(),
        "packages": {d.name: d.version for d in sorted(distributions(), key=lambda d: d.name.lower())},
    }


def run(
    scenario: str,
    params: dict[str, Any] | None = None,
    *,
    device: str = "cpu",
    timeout: int = 0,
    python: Sequence[str] = (sys.executable,),
    script: str = __file__,
    env: Mapping[str, str] = os.environ,
) -> dict[str, Any]:
    """Measure a scenario in a new process, and return its measures with what they were obtained on.

    :param scenario: Name of the scenario, in the ``SCENARIOS`` of ``script``.
    :param params: Arguments of the scenario.
    :param device: Either "cpu" or "cuda". On CPU, the GPUs are hidden from the process.
    :param timeout: Kill the process if the run itself takes more than this number of seconds. 0 to disable.
    :param python: Command that starts Python, in any environment with PyTorch and what the scenario imports.
    :param script: Script to run: this one, or one that adds its own scenarios and then calls ``main``.
    :param env: Environment variables of the process.
    """
    spec = {"scenario": scenario, "params": params or {}, "device": device, "timeout": timeout}
    command = [*python, script, "--measure", json.dumps(spec)]
    with tempfile.TemporaryDirectory() as tmp:  # Removed even if the process is killed
        extra = {"TQDM_DISABLE": "1", "TMPDIR": tmp} | ({"CUDA_VISIBLE_DEVICES": ""} if device == "cpu" else {})
        process = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True, env={**env, **extra})
    now = datetime.now(UTC).isoformat(timespec="seconds")
    return {"scenario": scenario, **spec["params"], "measured_at": now} | json.loads(process.stdout.splitlines()[-1])


def checkout() -> str | None:
    """Describe the commit of this repository, and whether it has uncommitted changes."""
    command = ["git", "-C", str(Path(__file__).parent), "describe", "--tags", "--always", "--dirty"]
    process = subprocess.run(command, check=False, capture_output=True, text=True)
    return process.stdout.strip() or None


def main() -> int:
    """Measure the scenarios one after the other, and print a table."""
    if sys.argv[1:2] == ["--measure"]:  # In the process started by ``run``
        print(json.dumps(measure(**json.loads(sys.argv[2]))))
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(SYNTHETIC), help="Run only these synthetic scenarios")
    parser.add_argument(
        "--zerospeech",
        nargs=2,
        metavar=("ITEM", "FEATURES"),
        help="Run the ZeroSpeech ABX on this data instead, within and across speakers",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--json", type=Path, help="Save the results to this JSON file")
    args = parser.parse_args()
    jobs: list[tuple[str, str, dict[str, Any]]] = [(name, name, {}) for name in args.only or SYNTHETIC]
    if args.zerospeech:
        item, features = (str(Path(path).resolve(strict=True)) for path in args.zerospeech)
        data = {"item": item, "features": features}
        real = [(f"zerospeech-{s}", "zerospeech", data | {"speaker": s}) for s in ("within", "across")]
        jobs = (jobs if args.only else []) + real

    commit, results, failed = checkout(), [], []
    for label, scenario, params in jobs:
        try:
            result = run(scenario, params, device=args.device)
        except subprocess.CalledProcessError as error:
            failed.append(label)
            print(f"{label} failed: {error}", file=sys.stderr)
            continue
        results.append({"commit": commit} | result)
        gpu = f"  GPU {result['gpu_allocated_bytes'] / 2**20:6.0f} MiB" if args.device == "cuda" else ""
        print(
            f"{label:<20} {result['seconds']:7.2f} s{gpu}  CPU {result['cpu_rss_bytes'] / 2**20:6.0f} MiB "
            f"(+{result['cpu_added_bytes'] / 2**20:6.0f} MiB)  score {result['score']:.9g}",
            flush=True,
        )
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
