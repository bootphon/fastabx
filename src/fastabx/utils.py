"""Various utilities."""

import json
import os
from collections.abc import Mapping

import torch

__all__ = []

type JSONScalar = str | int | float | bool | None
type JSONValue = JSONScalar | list[JSONValue] | Mapping[str, JSONValue]


def resolve_device(device: str | torch.device | None) -> torch.device:
    """Resolve where the features are stored, from what the user asked for."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def with_librilight_bug() -> bool:
    """Whether to reproduce the results from LibriLight ABX or not."""
    return os.getenv("FASTABX_WITH_LIBRILIGHT_BUG", "0") == "1"


def hide_progress(*, progress: bool) -> bool:
    """Whether a progress bar must be hidden. ``TQDM_DISABLE`` takes precedence."""
    return bool(os.getenv("TQDM_DISABLE")) or not progress


def display_name(value: object) -> str:
    """Short readable name of a distance or an alignment, for ``repr`` and error messages."""
    if isinstance(value, str):
        return value
    return getattr(value, "__name__", type(value).__name__)


def print_fastabx_output(score: float, output: str = "text", **kwargs: JSONValue) -> None:
    """Help function to format fastabx CLI output."""
    match output:
        case "json":
            formatted = json.dumps(kwargs | {"score": score})
        case _:
            formatted = f"ABX error rate: {score:.3%}"
    print(formatted)
