"""Parameters for tuning performance, memory and their tradeoff. None affect the final scores."""

__all__ = ["Limits"]


class Limits:
    """What bounds the memory taken at once. A namespace, not meant to be instantiated.

    Set an attribute to override a limit in the whole process, for example ``Limits.gather_chunk_rows = 1024``.
    Limits are read each time they are used, and must be positive integers.
    """

    # Number of rows gathered and padded in a single batched read.
    gather_chunk_rows: int = 8192

    # Number of target rows compared at once.
    max_score_chunk_rows: int = 8192

    # Number of accumulated B columns after which the per-cell reduction is flushed.
    reduction_flush_cols: int = 2**18
