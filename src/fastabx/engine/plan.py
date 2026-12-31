"""What is computed together: which groups of cells share a computation, and how it is cut into blocks."""

import math
from collections.abc import Generator, Sequence

import numpy as np
import polars as pl
import torch

from fastabx.accessor import Accessor
from fastabx.constraints import Constraints
from fastabx.distance import Distance, paired_distance_function
from fastabx.limits import Limits, Strategy
from fastabx.task import Task

__all__ = []

# Columns of a table of groups that describe its cells, as read by :py:func:`describe_group`.
GROUP_COLUMNS = ("index_x", "index_a", "__pos", "index_b", "targets")


def condition_name(column: str) -> str:
    """Name of a condition in a table of groups, distinct from the other columns whatever the user calls it."""
    return f"__condition_{column}"


def find_groups(cells: pl.DataFrame, conditions: Sequence[str] = ()) -> pl.DataFrame:
    """Group the cells that share the same X and A sample sets.

    Each row is a group: its ``index_x`` and ``index_a``, the ``__pos`` positions of its cells in ``cells`` with
    their ``index_b``, and its number of ``(x, target)`` pairs, the targets being the A and every cell's B. The
    ``conditions`` are columns of ``cells`` to keep, read from the first cell of each group and named by
    :py:func:`condition_name`.
    """
    names = [condition_name(column) for column in conditions]
    return (
        cells.lazy()
        .select("index_x", "index_a", "index_b", *(pl.col(c).alias(condition_name(c)) for c in conditions))
        .with_row_index("__pos")
        .with_columns(__nb=pl.col("index_b").list.len().cast(pl.Int64))
        .group_by(["index_x", "index_a"], maintain_order=True)
        .agg("__pos", "index_b", pl.col("__nb").sum(), pl.col(names).first())
        .with_columns(pairs=pl.col("index_x").list.len() * (pl.col("index_a").list.len() + pl.col("__nb")))
        .select("index_x", "index_a", "__pos", "index_b", "pairs", *names)
        .collect()
    )


def split_groups(
    task: Task, distance: Distance, *, constraints: Constraints | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split the groups of a task between those whose pairs are listed and compared many at a time, and the others.

    Only small groups on GPU, without constraints and with a built-in distance, are in the first set: a custom
    :py:class:`.Distance` compares two whole batches, not pairs.
    """
    groups = find_groups(task.cells, [column for columns in condition_columns(task) for column in columns])
    if constraints is not None or paired_distance_function(distance) is None:
        return groups.clear(), groups
    small = groups["pairs"] <= Strategy.max_pairs_in_small_group.get(task.dataset.accessor.device.type, 0)
    return groups.filter(small), groups.filter(~small)


def condition_columns(task: Task) -> list[list[str]]:
    """Columns of the cells holding each of the BY and ACROSS conditions."""
    columns = [[c] for c in task.by] + [[c, f"{c}_x"] for c in task.across]
    return [names for names in columns if set(names) <= set(task.cells.columns)]


def count_unique(cluster: np.ndarray, lists: pl.Series) -> np.ndarray:
    """Count the distinct integers in the lists of each cluster."""
    values = lists.explode(empty_as_null=False).to_numpy().astype(np.int64)
    span = int(values.max()) + 1
    codes = pl.Series(np.repeat(cluster, lists.list.len().to_numpy()) * span + values)
    return np.bincount(codes.unique().to_numpy() // span)


def number_clusters(groups: pl.DataFrame, columns: list[str]) -> np.ndarray:
    """Give a number to each cluster of groups that agree on some conditions, of ``Limits.max_shared_pairs`` pairs."""
    key = pl.struct(map(condition_name, columns)).rank("dense") if columns else pl.lit(0)
    part = (pl.col("pairs").cum_sum().over("__key") - 1) // Limits.max_shared_pairs
    return (
        groups.with_columns(__key=key)
        .with_columns(__part=part)
        .select(cluster=pl.struct("__key", "__part").rank("dense").cast(pl.Int64) - 1)["cluster"]
        .to_numpy()
    )


def launch_cost(device: torch.device) -> int:
    """Return the ``Strategy.launch_cost`` of a device."""
    return Strategy.launch_cost.get(device.type, Strategy.launch_cost["cuda"])


def weigh_clusters(
    cluster: np.ndarray, groups: pl.DataFrame, pair_cost: float, launch: int
) -> tuple[np.ndarray, float, int]:
    """Choose which clusters of groups should share a matrix, for the lowest total cost.

    :param cluster: The number of the cluster of each group.
    :param groups: The groups, with their ``targets``.
    :param pair_cost: The cost of comparing one pair of sequences.
    :param launch: The cost of one launch, in the same unit.
    :returns: Whether each cluster shares a matrix, the total cost, and the number of computations to launch.
    """
    size, needed = np.bincount(cluster), np.bincount(cluster, weights=groups["pairs"].to_numpy())
    compared = count_unique(cluster, groups["index_x"]) * count_unique(cluster, groups["targets"])
    together = compared * pair_cost + Strategy.launches_per_cluster * launch
    apart = needed * pair_cost + size * launch
    is_bounded = compared <= np.minimum(Strategy.max_waste * needed, 2 * Limits.max_shared_pairs)
    keep = (size > 1) & (together < apart) & is_bounded
    return keep, np.where(keep, together, apart).sum(), np.where(keep, 1, size).sum()


def choose_clusters(
    groups: pl.DataFrame, conditions: list[list[str]], pair_cost: float, launch: int
) -> tuple[np.ndarray, np.ndarray]:
    """Find the cheapest clusters of groups: those that agree on every condition, or on all of them but one.

    :param groups: The groups, with their ``targets``.
    :param conditions: The columns of each condition, from :py:func:`condition_columns`.
    :param pair_cost: The cost of comparing one pair of sequences.
    :param launch: The cost of one launch, in the same unit.
    :returns: The number of the cluster of each group, and whether the group shares the matrix of its cluster.
    """
    cluster, is_shared = np.arange(len(groups)), np.zeros(len(groups), dtype=bool)
    if not conditions:
        return cluster, is_shared
    lowest = groups["pairs"].to_numpy().astype(np.int64).sum() * pair_cost + len(groups) * launch
    for subset in [conditions, *(conditions[:i] + conditions[i + 1 :] for i in range(len(conditions)))]:
        candidate = number_clusters(groups, [column for columns in subset for column in columns])
        keep, cost, launches = weigh_clusters(candidate, groups, pair_cost, launch)
        if cost < lowest:
            cluster, is_shared, lowest = candidate, keep[candidate], cost
        if launches * launch < lowest / 10:  # There is little left to gain from fewer launches.
            break
    return cluster, is_shared


def share_groups(task: Task, groups: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Find which groups should read their distances from a common matrix.

    Groups that have some conditions in common compare many of the same sequences. A cluster of such groups launches a
    single computation, but it compares all their X to all their targets, and some of those pairs may belong to no
    group. The clusters are the groups that agree on every BY and ACROSS condition, or on all of them but one: use the
    cheapest of these, and leave out the groups that are cheaper to score on their own.

    A group that is too large to be gathered at once, or that is worth splitting into blocks of similar lengths, makes
    a cluster by itself.

    :param task: The task the groups come from.
    :param groups: Some groups from :py:func:`split_groups`.
    :returns: The groups that belong to a cluster, and the others. They have three more columns: ``targets``, their A
        then every cell's B, the length of their ``longest`` sequence, and the number of their ``cluster``.
    """
    accessor = task.dataset.accessor
    flat_b = pl.col("index_b").list.eval(pl.element().explode(empty_as_null=False))
    groups = groups.with_columns(targets=pl.concat_list("index_a", flat_b))
    if groups.is_empty():
        empty = groups.with_columns(longest=pl.lit(0), cluster=pl.lit(0))
        return empty, empty
    launch = launch_cost(accessor.device)
    longest, mean_length = group_lengths(accessor, groups)
    cluster, is_shared = choose_clusters(groups, condition_columns(task), mean_length**2, launch)

    rows = (groups["index_x"].list.len() + groups["targets"].list.len()).to_numpy()
    is_large = (rows > Limits.gather_chunk_rows) | (rows * longest > Limits.max_gathered_frames)
    is_large |= groups["pairs"].to_numpy().astype(np.int64) * longest**2 > Strategy.launches_in_large_group * launch
    alone = cluster.max() + 1 + np.arange(len(groups))
    groups = groups.with_columns(longest=pl.Series(longest), cluster=pl.Series(np.where(is_shared, cluster, alone)))
    in_cluster = pl.Series(is_shared | is_large)
    return groups.filter(in_cluster), groups.filter(~in_cluster)


def group_lengths(accessor: Accessor, groups: pl.DataFrame) -> tuple[np.ndarray, float]:
    """Length of the longest sequence of each group, and mean length of all their sequences."""
    flat = {name: groups[name].explode(empty_as_null=False) for name in ("index_x", "targets")}
    items = pl.concat(flat.values()).unique().sort().to_numpy()
    lengths = np.zeros(int(items[-1]) + 1, dtype=np.int64)
    lengths[items] = accessor.lengths(items.tolist())
    longest = np.zeros(len(groups), dtype=np.int64)
    for name, indices in flat.items():
        sizes = groups[name].list.len().to_numpy().astype(np.int64)
        in_order = lengths[indices.to_numpy()]
        longest = np.maximum(longest, np.maximum.reduceat(in_order, np.cumsum(sizes) - sizes))
    return longest, float(lengths[items].mean())


def fits_in_gather(rows: int, length: int) -> bool:
    """Whether ``rows`` sequences padded to ``length`` frames are within the limits of a single gather."""
    return rows <= Limits.gather_chunk_rows and rows * length <= Limits.max_gathered_frames


def chunk_shape(nx: int, total: int, frames_per_pair: int, *, max_rows: int, max_elements: int) -> tuple[int, int]:
    """Choose how many X rows and target rows are compared at once.

    At most ``max_rows`` targets, and at most ``max_elements`` elements in the ``(x rows, target rows, frames,
    frames)`` lattice. The X side is only split when a single target row per call would still exceed the budget.
    """
    pairs = max(1, max_elements // frames_per_pair)
    targets = max(1, min(total, max_rows, pairs // nx))
    return min(nx, max(1, pairs // targets)), targets


def length_blocks(lengths: np.ndarray, ratio: float) -> list[tuple[int, int]]:
    """Split increasing lengths into ``[start, stop[`` blocks whose longest is at most ``ratio`` times the shortest.

    Each block fits in a gather, see :py:func:`fits_in_gather`, unless it is a single sequence.
    """
    max_rows, start, blocks = Limits.gather_chunk_rows, 0, []
    while start < len(lengths):
        stop = int(lengths.searchsorted(lengths[start] * ratio, side="right"))
        rows = min(max_rows, Limits.max_gathered_frames // int(lengths[stop - 1]))
        stop = min(stop, start + max(1, rows))
        blocks.append((start, stop))
        start = stop
    return blocks


def matrix_blocks(
    x_lengths: np.ndarray, target_lengths: np.ndarray, launch: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Choose the blocks of X and of targets to compare, given their increasing lengths.

    Blocks of similar lengths need little padding, but there are more of them to launch: take the cheapest compromise.
    """
    padded = len(x_lengths) * int(x_lengths[-1]) * len(target_lengths) * int(target_lengths[-1])
    ratios = Strategy.length_ratios if padded > launch else (math.inf,)

    def cost(blocks: tuple[list[tuple[int, int]], list[tuple[int, int]]]) -> int:
        frames = [
            sum((stop - start) * int(lengths[stop - 1]) for start, stop in side)
            for side, lengths in zip(blocks, (x_lengths, target_lengths), strict=True)
        ]
        return math.prod(frames) + len(blocks[0]) * len(blocks[1]) * launch

    return min(((length_blocks(x_lengths, r), length_blocks(target_lengths, r)) for r in ratios), key=cost)


def pair_blocks(x_lengths: np.ndarray, target_lengths: np.ndarray) -> Generator[tuple[int, int], None, None]:
    """Split pairs sorted by target length, then by X length, into the ``[start, stop[`` blocks compared at once.

    The targets of a block all have the same length. It has at most ``Limits.gather_chunk_rows`` and
    ``Limits.max_score_chunk_rows`` pairs. Once padded, its X and its targets have at most
    ``Limits.max_gathered_frames`` frames each, and its lattice at most ``Limits.max_lattice_elements`` elements.
    """
    max_rows, max_elements = min(Limits.gather_chunk_rows, Limits.max_score_chunk_rows), Limits.max_lattice_elements
    starts = np.flatnonzero(np.diff(target_lengths, prepend=-1)).tolist()
    for first, last in zip(starts, [*starts[1:], len(target_lengths)], strict=True):
        stop = last
        while stop > first:  # Backwards: the last X is the longest of the block, so it gives the padded length.
            x_length, target_length = int(x_lengths[stop - 1]), int(target_lengths[first])
            rows = min(
                max_rows,
                max_elements // (x_length * target_length),
                Limits.max_gathered_frames // max(x_length, target_length),
            )
            start = max(first, stop - max(1, rows))
            yield start, stop
            stop = start
