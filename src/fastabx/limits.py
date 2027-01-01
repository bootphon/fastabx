"""Every number that sets how the computations are laid out: the memory they take, and which way is the fastest.

None of them changes a score, beyond the rounding of a distance.
"""

import math
import os
from collections.abc import Mapping
from types import MappingProxyType

__all__ = ["InvalidEnvironmentVariableError"]


class InvalidEnvironmentVariableError(ValueError):
    """A ``FASTABX_*`` environment variable does not hold the kind of value it expects."""

    def __init__(self, name: str, value: str) -> None:
        super().__init__(
            f"The environment variable {name} must be a positive integer, but it is set to {value!r}. "
            f"Unset it to go back to the default."
        )


class Tunable:
    """A limit that users can set with an environment variable: ``FASTABX_`` followed by its name in upper case.

    The variable is read each time the limit is, so setting it after ``import fastabx`` still takes effect.
    """

    def __init__(self, default: int) -> None:
        self.default = default

    def __set_name__(self, owner: type, name: str) -> None:
        self.variable = f"FASTABX_{name.upper()}"

    def __get__(self, instance: object, owner: type | None = None) -> int:
        value = os.getenv(self.variable)
        if value is None:
            return self.default
        try:
            parsed = int(value)
        except ValueError:
            raise InvalidEnvironmentVariableError(self.variable, value) from None
        if parsed < 1:
            raise InvalidEnvironmentVariableError(self.variable, value)
        return parsed


class Limits:
    """What bounds the memory taken at once, read as ``Limits.<name>``. A namespace, not meant to be instantiated.

    The :py:class:`Tunable` ones are public, and documented in ``docs/api.md``. The others are internal.
    """

    # --- Loading ---

    # Size of the blocks of features that are checked, moved to the device and sliced at once when loading a dataset.
    loading_block_bytes: int = 2**25

    # --- Reading from the accessor ---

    # Number of rows gathered and padded in a single batched read.
    gather_chunk_rows = Tunable(8192)

    # Number of frames, padding included, read at once. Without this limit, reading long sequences takes much more
    # memory than the frame lattice. With 768 dimensions in float32, this is 100 MB.
    max_gathered_frames: int = 2**15

    # Number of frames of the X of a matrix, up to which they are read once and kept while going through the targets.
    max_kept_frames: int = 4 * max_gathered_frames

    # --- Computing distances ---

    # Number of elements of the frame-level distance lattice built at once.
    max_lattice_elements = Tunable(2**26)

    # Number of target rows, or of pairs of small groups, compared at once.
    max_score_chunk_rows = Tunable(8192)

    # Number of pairs of small groups that are listed at once. Each one costs a few dozen bytes of indices.
    pairs_chunk: int = 2**20

    # Number of (x, target) pairs of the groups that share one matrix of distances: 128 MB in float32.
    max_shared_pairs: int = 2**25

    # --- Counting triplets ---

    # Number of accumulated B columns after which the per-cell reduction is flushed.
    reduction_flush_cols = Tunable(2**18)

    # Number of (x, a, b) triplets compared at once when counting under constraints. Each one costs a few bytes of
    # boolean temporaries (its validity and two comparisons), so this bounds that step whatever the size of the group.
    constrained_count_chunk: int = 2**24

    # Largest number of distinct (x, a, b) combinations of the constrained labels whose validity is tabulated once for
    # the whole task. Beyond that, each block of triplets evaluates the constraints on the combinations it contains.
    max_constraint_table: int = 2**22

    # --- Bootstrap ---

    # Number of elements of the intermediate results when counting or collapsing the bootstrap replicates.
    bootstrap_chunk_elems = Tunable(2**24)


class Strategy:
    """What decides how the distances of a group are computed, read as ``Strategy.<name>``. A namespace too.

    Only the runtime depends on these values.
    """

    # On each type of device, groups with at most this many (x, target) pairs are scored many at a time, from one flat
    # list of pairs. Launching the computation of such a small group on a GPU costs more than the computation itself.
    # Larger groups are scored one by one: comparing all their X to all their targets at once reads each sequence once,
    # instead of once per pair. On CPU a launch is cheap and those repeated reads dominate, all the more with few
    # threads or without MKL (as on macOS), where ``torch.bmm`` is slow: every group is scored one by one.
    max_pairs_in_small_group: Mapping[str, int] = MappingProxyType({"cpu": 0, "cuda": 1024})

    # On each type of device, groups that share a matrix are also counted many at a time from the list of their pairs,
    # when they have at most this many on average. Beyond, sorting each group by itself is faster.
    max_pairs_counted_together: Mapping[str, int] = MappingProxyType({"cpu": 0, "cuda": 2**15})

    # Cost of launching one comparison of two batches of sequences on each type of device, as the number of frame
    # distances computed in the same time. Being wrong by a factor of a few barely changes the runtime.
    launch_cost: Mapping[str, int] = MappingProxyType({"cpu": 2**14, "cuda": 2**18})

    # A matrix shared by several groups is read, compared and looked up in more steps than a group: count as many
    # launches.
    launches_per_cluster: int = 4

    # Groups that take longer than this many launches to compute are read by blocks of similar lengths.
    launches_in_large_group: int = 16

    # A shared matrix has at most this many times the pairs its groups need. The frames of a custom distance may cost
    # far more than expected to compare: this bounds the time lost when they do.
    max_waste: int = 6

    # How much longer the longest sequence of a block may be than its shortest one. The best of these is used.
    length_ratios: tuple[float, ...] = (1.25, 1.5, 2.0, math.inf)
