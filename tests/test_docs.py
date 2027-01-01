"""The Python examples of the README and of the documentation run as they are written.

Only errors are detected: the results given in the comments of the examples come from real data, and are not checked.
The blocks executed by markdown-exec when building the documentation are left out.
"""

import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from fastabx import Dataset, Task

ROOT = Path(__file__).parents[1]
BLOCK = re.compile(r"^```python\n(?P<code>.*?)^```$", re.MULTILINE | re.DOTALL)
ITEM, FEATURES = "./triphone-dev-clean.item", "./hubert-l11-dev-clean"  # Names used throughout the documentation.

# Examples that cannot run, identified by a part of their code.
SKIPPED = {
    "docs/advanced/extending.md": ["def edit(", "class MyAccessor:"],  # Skeletons.
    "docs/advanced/performance.md": ['device="cuda:1"'],  # Needs two GPUs.
    "docs/advanced/statistics.md": ["import scipy.stats", "def compare_all("],  # Need SciPy and many models.
    "docs/api.md": ["def edit("],  # Skeleton.
    "docs/examples/constraints.md": ['pl.read_csv("labels.csv")'],  # Needs other data.
    "docs/examples/external.md": ["import torchaudio", "from transformers"],  # Needs models and audio files.
    "docs/items.md": ['"./shapes.item"'],  # Needs other data.
}

# What the examples of a page use without defining it, besides the dataset and the task.
SETUP = {
    "docs/advanced/statistics.md": """
from fastabx import Score
score = Score(task, "angular")
scores = english_models = layer_5 = layer_11 = [score, Score(task, "euclidean")]
japanese_models = [Score(task, "cosine")]
table = (
    score.details(levels=[("prev-phone", "next-phone")])
    .join(pl.DataFrame({"model": [0, 1]}), how="cross")
    .with_columns(pl.col("score") + 0.1 * pl.col("model"))
)
""",
}


def examples(page: Path) -> list[str]:
    """Code of each example of a page, after as many empty lines as needed for errors to show the line in the page."""
    text = page.read_text(encoding="utf-8")
    return ["\n" * text.count("\n", 0, block.start("code")) + block["code"] for block in BLOCK.finditer(text)]


PAGES = {
    page.relative_to(ROOT).as_posix(): page
    for page in [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    if examples(page)
}


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Move to a directory with a small item file and its features."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    rows = ["#file onset offset #phone prev-phone next-phone speaker"]
    for name in (FEATURES, "./features"):
        Path(name).mkdir()
    for speaker in range(3):
        features = torch.from_numpy(rng.standard_normal((400, 8), dtype=np.float32))
        for name in (FEATURES, "./features"):
            torch.save(features, Path(name) / f"file{speaker}.pt")
        for i in range(60):
            onset, phone, previous = 0.12 * i, "AB"[i % 2], "CD"[i // 2 % 2]
            rows.append(f"file{speaker} {onset:.2f} {onset + 0.1:.2f} {phone} {previous} E s{speaker}")
    Path(ITEM).write_text("\n".join(rows) + "\n", encoding="utf-8")


@pytest.mark.usefixtures("corpus")
@pytest.mark.parametrize("name", PAGES)
def test_examples_run(name: str) -> None:
    """Run the examples of a page in order: each can use what the previous ones have imported or defined.

    The names that the documentation uses without defining them are set again before each example.
    """
    namespace: dict[str, object] = {"pl": pl}
    for code in [SETUP.get(name, ""), *examples(PAGES[name])]:
        if any(part in code for part in SKIPPED.get(name, [])):
            continue
        dataset = Dataset.from_item(ITEM, FEATURES, 50)
        task = Task(dataset, on="#phone", by=["next-phone", "prev-phone", "speaker"])
        namespace |= {"item": ITEM, "features": FEATURES, "dataset": dataset, "task": task}
        exec(compile(code, PAGES[name], "exec"), namespace)  # ruff: ignore[exec]


@pytest.mark.parametrize(("name", "part"), [(name, part) for name, parts in SKIPPED.items() for part in parts])
def test_skipped_examples_exist(name: str, part: str) -> None:
    """Each entry of ``SKIPPED`` matches one example, so that the list follows the documentation."""
    assert sum(part in code for code in examples(PAGES[name])) == 1
