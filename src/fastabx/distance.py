"""Distance computation."""

import math
from collections.abc import Callable
from typing import Literal

import torch
from torch import Tensor

from fastabx.alignment import Alignment, AlignmentName, alignment_function
from fastabx.cell import Cell
from fastabx.verify import verify_continuous_dtype, verify_no_nan_distance

__all__ = ["Distance", "DistanceName", "IdenticalDistanceDimensionError", "abx_on_cell"]

type Distance = Callable[[Tensor, Tensor], Tensor]
type DistanceName = Literal["euclidean", "cosine", "angular", "kl_symmetric", "identical"]

_MIN_NORM, _MAX_NORM = 1e-12, 1e12  # Between norms in this range, dot products in float32 do not {over,under}flow


def frame_norms(x: Tensor) -> tuple[Tensor, Tensor | None] | None:
    """Return the norm of each frame of a ``(n, s, d)`` batch, set to 1 for null frames, and which frames are null.

    The second value is ``None`` when no frame is null. Return ``None`` if dot products between these frames could
    overflow or underflow: they must then be computed on normalized frames.
    """
    verify_continuous_dtype(x)
    if x.dtype not in {torch.float32, torch.float64}:
        return None
    norms = x.norm(dim=-1)
    null = norms == 0
    ordinary = (norms > _MIN_NORM) & (norms < _MAX_NORM)
    if ordinary.all():
        return norms, None
    if not (ordinary | null).all() or x[null].any():  # The squares of a tiny frame underflow: its norm is 0 too.
        return None
    return norms.masked_fill_(null, 1.0), null


def unit_frames(x: Tensor) -> Tensor:
    """Return a copy of a ``(n, s, d)`` batch with its frames L2 normalized, and one more dimension for null frames.

    The additional dimension is 1 for null frames and 0 otherwise: they are then at angular distance 0 from each
    other, and 0.5 from any other frame.
    """
    found = frame_norms(x)
    out = x.new_empty((*x.shape[:-1], x.size(-1) + 1))
    head, border = out[..., :-1], out[..., -1]
    if found is not None:
        norms, null = found
        torch.div(x, norms.unsqueeze(-1), out=head)
        border.zero_() if null is None else border.copy_(null)
        return out
    scale = x.norm(p=float("inf"), dim=-1, keepdim=True)
    null = scale == 0
    torch.div(x, scale.masked_fill_(null, 1.0), out=head)
    norms = head.norm(dim=-1, keepdim=True, dtype=torch.float64 if x.dtype == torch.float64 else torch.float32)
    head.div_(norms.masked_fill_(null, 1.0))
    border.copy_(null.squeeze(-1))
    return out


def distance_function(distance: DistanceName | Distance) -> Distance:
    """Return the corresponding distance function, or pass a custom one through unchanged.

    :param distance: Either the name of a built-in distance, or any callable satisfying
        the :py:class:`.Distance` type alias.
    """
    if not isinstance(distance, str):
        if not callable(distance):
            msg = "distance must be a string or a callable"
            raise TypeError(msg)
        return distance
    if distance not in BUILTIN_DISTANCES:
        msg = f"Unknown distance: {distance!r}. Choose {', '.join(BUILTIN_DISTANCES)}, or pass a callable."
        raise ValueError(msg)
    return BUILTIN_DISTANCES[distance]


def kl_symmetric_distance(a1: Tensor, a2: Tensor, epsilon: float = 1e-6) -> Tensor:
    """KL symmetric distance. The two tensors must correspond to probability distributions.

    Each row's log is centred to mean zero before the matmuls: equivalent for probability
    distributions and better precision near 0 in float32.
    """
    n1, s1, d = a1.size()
    n2, s2, d = a2.size()
    p, q = a1.view(n1 * s1, d), a2.view(n2 * s2, d)
    log_p = (p + epsilon).log()
    log_q = (q + epsilon).log()
    log_p -= log_p.mean(1, keepdim=True)
    log_q -= log_q.mean(1, keepdim=True)
    self_p = (p * log_p).sum(1).unsqueeze(1)
    self_q = (q * log_q).sum(1).unsqueeze(0)
    cross = p @ log_q.T + log_p @ q.T
    return (0.5 * (self_p + self_q - cross)).view(n1, s1, n2, s2).transpose(1, 2)


def unit_angular_distance(a1: Tensor, a2: Tensor) -> Tensor:
    """Angular distance between frames already normalized by :py:func:`unit_frames`."""
    n1, s1, d = a1.size()
    n2, s2, d = a2.size()
    dot_prods = torch.mm(a1.view(n1 * s1, d), a2.view(n2 * s2, d).T).view(n1, s1, n2, s2).transpose(1, 2)
    return dot_prods.clamp_(-1, 1).acos_().div_(math.pi)


def angular_distance(a1: Tensor, a2: Tensor) -> Tensor:
    """Angular distance (default). Null frames are at distance 0 from each other, and 0.5 from any other frame."""
    return unit_angular_distance(unit_frames(a1), unit_frames(a2))


def euclidean_distance(a1: Tensor, a2: Tensor) -> Tensor:
    """Euclidean distance."""
    n1, s1, d = a1.size()
    n2, s2, d = a2.size()
    dist = torch.cdist(a1.view(n1 * s1, d), a2.view(n2 * s2, d), compute_mode="donot_use_mm_for_euclid_dist")
    return dist.view(n1, s1, n2, s2).transpose(1, 2)


class IdenticalDistanceDimensionError(ValueError):
    """The "identical" distance got features with more than one dimension."""

    def __init__(self, dim: int) -> None:
        super().__init__(
            f"The 'identical' distance compares discrete units, so the features must have a single "
            f"dimension of shape (length, 1), but they have {dim}. Either encode each unit as one "
            f"integer, or use a distance defined on vectors ('euclidean', 'angular', 'kl_symmetric')."
        )


def identical_distance(a1: Tensor, a2: Tensor) -> Tensor:
    """0/1 distance. Useful for computing the ABX on discrete speech units."""
    n1, s1, d = a1.size()
    n2, s2, _ = a2.size()
    if d != 1:
        raise IdenticalDistanceDimensionError(d)
    return (a1.view(n1, 1, s1, 1) != a2.view(1, n2, 1, s2)).float()


# To add a distance, add it here and to ``DistanceName``.
BUILTIN_DISTANCES: dict[str, Distance] = {
    "angular": angular_distance,
    "cosine": angular_distance,  # An alias
    "euclidean": euclidean_distance,
    "kl_symmetric": kl_symmetric_distance,
    "identical": identical_distance,
}


def distance_matrix(
    x: Tensor,
    sx: Tensor,
    y: Tensor,
    sy: Tensor,
    distance: Distance,
    *,
    alignment: Alignment,
    symmetric: bool,
) -> torch.Tensor:
    """Compute the ``(nx, ny)`` distance matrix between all X and all Y.

    ``distance`` builds the frame-level cost lattice and ``alignment`` reduces it to one distance per pair.
    """
    cost = distance(x, y)
    if cost.size(2) == 1 and cost.size(3) == 1:
        return cost.squeeze(2, 3)
    return alignment(cost, sx, sy, symmetric=symmetric)


def abx_on_cell(
    cell: Cell,
    distance: DistanceName | Distance = "angular",
    *,
    alignment: AlignmentName | Alignment = "dtw",
) -> torch.Tensor:
    """Compute the ABX of a ``cell`` using the given ``distance``.

    Returns the ABX error rate (1 - discriminability) of the cell, as a scalar tensor.

    :param cell: The cell to compute the ABX on.
    :param distance: The distance to use, either the name of a built-in one ("euclidean", "cosine",
        "angular", "kl_symmetric", "identical") or a custom :py:class:`.Distance` callable.
        Defaults to "angular". With "kl_symmetric", the features must be probability distributions.
    :param alignment: How to align sequences that span several frames, either the name of a built-in alignment
        ("dtw") or a custom :py:class:`.Alignment`, as in :py:class:`.Score`. Defaults to "dtw". Never called on the
        distance matrices whose lattice is ``1x1``.
    """
    frame_distance = distance_function(distance)
    align = alignment_function(alignment)
    symmetric = cell.is_symmetric
    x, a, b = cell.x, cell.a, cell.b
    dxa = distance_matrix(x.data, x.sizes, a.data, a.sizes, frame_distance, alignment=align, symmetric=symmetric)
    dxb = distance_matrix(x.data, x.sizes, b.data, b.sizes, frame_distance, alignment=align, symmetric=False)
    verify_no_nan_distance(dxa, dxb)
    if symmetric:
        dxa.fill_diagonal_(float("inf"))
    nx, na = dxa.size()
    nx, nb = dxb.size()
    sc = 0.5 * (1 - torch.sign(dxa.view(nx, na, 1) - dxb.view(nx, 1, nb)))
    total = sc.sum(dtype=torch.float64)
    return 1 - total / total.new_tensor(len(cell))
