"""Grouped scoring engine: gather cells sharing the same (X, A) and reduce their distances to per-cell scores.

The distances of a group are obtained in one of three ways, whichever launches and computes the least:

- On GPU, small groups are scored many at a time, from a flat list of their (x, target) pairs, with a built-in distance
  and without constraints (:py:func:`compare_small_groups`).
- Groups that compare many of the same sequences read their distances from a common matrix, computed by blocks of
  similar lengths. A large group is computed by blocks too (:py:func:`matrix_distances`).
- The others are read together, and compared one by one (:py:func:`gathered_distances`).

Each way yields the :py:class:`GroupDistances` of one group at a time, whose triplets are then counted by
:py:class:`GroupReducer`. On GPU this is slow for small groups: those of the first two ways are counted many at a time
instead, from the list of their pairs, and yielded as :py:class:`PairDistances`.

:py:class:`BootstrapReducer` counts the triplets of each bootstrap replicate from the same distances.
"""

from fastabx.engine.count import GroupDistances, GroupReducer, PairDistances
from fastabx.engine.distances import score_groups
from fastabx.engine.resample import BootstrapReducer

__all__ = ["BootstrapReducer", "GroupDistances", "GroupReducer", "PairDistances", "score_groups"]
