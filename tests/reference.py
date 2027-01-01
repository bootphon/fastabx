"""Reference implementations, slow and independent of the production code: scoring, and subsampling.

The ABX oracle is in pure loops. Used as the ground truth for cell-level scoring tests. Only supports pooled cells
(sequence length 1), which is enough to validate the production distance + scoring math.
DTW equivalence is covered by comparing the grouped engine against ``abx_on_cell``.

The subsampling one works on complete cells. It was the implementation of ``Subsampler`` up to fastabx 0.10, so it also
checks that the cells kept for a given seed never change.
"""

import math
from collections.abc import Sequence

import numpy as np
import polars as pl
import polars.selectors as cs

INDEX_COLUMNS = cs.by_name("index_a", "index_b", "index_x")


def _normalize(features: np.ndarray) -> np.ndarray:
    # math.hypot provides an independent, scale-safe norm; no production border representation is needed.
    return np.stack([row / (math.hypot(*row) or 1.0) for row in features])


def reference_pointwise_distance(name: str, x: np.ndarray, y: np.ndarray) -> float:
    """Pointwise distance between two feature vectors ``x`` and ``y``.

    For ``cosine``/``angular`` the inputs are assumed to be already normalised.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if name == "euclidean":
        return float(np.sqrt(((x - y) ** 2).sum()))
    if name in {"cosine", "angular"}:
        zero_x, zero_y = not np.any(x), not np.any(y)
        if zero_x or zero_y:
            return 0.5 * (zero_x != zero_y)
        dot = float(np.clip(np.dot(x, y), -1.0, 1.0))
        return math.acos(dot) / math.pi
    if name == "kl_symmetric":
        eps = 1e-6
        lp = np.log(x + eps)
        lq = np.log(y + eps)
        return float(0.5 * ((x * (lp - lq)).sum() + (y * (lq - lp)).sum()))
    if name == "identical":
        return 0.0 if x[0] == y[0] else 1.0
    msg = f"Unknown distance: {name}"
    raise ValueError(msg)


def reference_abx_pooled(
    a_features: Sequence[np.ndarray],
    b_features: Sequence[np.ndarray],
    x_features: Sequence[np.ndarray],
    distance: str,
    *,
    is_symmetric: bool,
) -> float:
    """Triplet-by-triplet ABX score for a cell with pooled features (one vector per item)."""
    a_arr = np.stack([np.asarray(v).reshape(-1) for v in a_features])
    b_arr = np.stack([np.asarray(v).reshape(-1) for v in b_features])
    x_arr = np.stack([np.asarray(v).reshape(-1) for v in x_features])
    if distance in {"cosine", "angular"}:
        a_arr = _normalize(a_arr)
        b_arr = _normalize(b_arr)
        x_arr = _normalize(x_arr)
    na, nb, nx = len(a_arr), len(b_arr), len(x_arr)
    total, count = 0.0, 0
    for ix in range(nx):
        for ia in range(na):
            if is_symmetric and ix == ia:
                continue
            dxa = reference_pointwise_distance(distance, x_arr[ix], a_arr[ia])
            for ib in range(nb):
                dxb = reference_pointwise_distance(distance, x_arr[ix], b_arr[ib])
                if dxa < dxb:
                    sc = 1.0
                elif dxa > dxb:
                    sc = 0.0
                else:
                    sc = 0.5
                total += sc
                count += 1
    return 1.0 - (total / count)


def _reference_subsample_each_cell(df: pl.LazyFrame, size: int, seed: int) -> pl.LazyFrame:
    """Subsample each cell by taking at most ``size`` instances of A, B, and X independently.

    The shuffle uses a single fixed ``seed`` under ``.over("__group")``. Because ``shuffle(seed)``
    applies the *same* permutation to every equal-length group, this is what keeps A and X in step
    for symmetric cells (where ``index_a == index_x``): both columns are shuffled identically, so
    ``.head(size)`` selects the same subset and the diagonal exclusion in scoring stays valid.

    The flip side is that the choice of which items survive is correlated across cells of the same
    size rather than drawn independently per cell. This is intentional (it preserves the A/X
    invariant and keeps the subsampling reproducible), but it is *not* an i.i.d. sample; do not rely
    on per-cell independence of the retained items.
    """
    return (
        df.with_row_index("__group")
        .with_columns(
            INDEX_COLUMNS.explode(empty_as_null=False).shuffle(seed=seed).implode().over("__group").list.head(size)
        )
        .select(cs.exclude("__group"))
    )


def _reference_subsample_across_group(df: pl.LazyFrame, size: int, seed: int) -> pl.LazyFrame:
    """Retain up to ``size`` observed tuples of X conditions for each A/B condition group."""
    x_cols = [c for c in df.collect_schema() if c.endswith("_x") and c != "index_x"]
    group_cols = df.select(~(INDEX_COLUMNS | cs.ends_with("_x"))).collect_schema().names()
    return (
        df.group_by(group_cols, maintain_order=True)
        .agg(pl.struct(x_cols).unique(maintain_order=True).shuffle(seed).head(size).alias("__group"))
        .explode("__group", empty_as_null=False)
        .unnest("__group")
        .join(df, on=[*group_cols, *x_cols], how="left", maintain_order="left")
    )


def reference_subsample(
    cells: pl.DataFrame, max_size_group: int | None, max_x_across: int | None, seed: int
) -> pl.DataFrame:
    """Subsample complete cells. ``max_x_across`` must be ``None`` without across conditions."""
    df = cells.lazy()
    if max_x_across is not None:
        df = _reference_subsample_across_group(df, max_x_across, seed)
    if max_size_group is not None:
        df = _reference_subsample_each_cell(df, max_size_group, seed)
    return df.collect()
