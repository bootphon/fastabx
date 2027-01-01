"""Bootstrap distribution of a single score, for the tests that compare it to ``Score.collapse``."""

import itertools
from collections.abc import Sequence

import numpy as np

from fastabx import Score, bootstrap


def collapsed_replicates(
    score: Score,
    *,
    levels: Sequence[tuple[str, ...] | str],
    resample: Sequence[str] = (),
    n_replicates: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Replicates of ``score.collapse(levels=levels)``: like it, average over the remaining conditions at the end."""
    averaged = itertools.chain.from_iterable([level] if isinstance(level, str) else level for level in levels)
    left = tuple(set(score.details(levels=[]).columns) - {*averaged, "score", "size"})
    levels = [*levels, left] if left else levels
    replicates = bootstrap(score, levels=levels, resample=resample, n_replicates=n_replicates, seed=seed)
    assert replicates.columns == ["replicate", "score"]
    return replicates["score"].to_numpy()
