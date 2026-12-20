"""Validation helpers shared by the case specs."""

from __future__ import annotations

import math
from typing import Any


def require_positive(name: str, *values: float) -> None:
    """Checks that values are finite and positive.

    Args:
        name: Name used in the error message.
        *values: The values.

    Raises:
        ValueError: If a value is not finite or not positive.
    """
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a finite positive number, got {value!r}")


def build_dataclass(cls: type, data: Any, what: str) -> Any:
    """Builds a dataclass from a dictionary with a readable error.

    Args:
        cls: The dataclass.
        data: Its keyword arguments.
        what: Name used in the error message.

    Returns:
        The instance.

    Raises:
        ValueError: If ``data`` is not a dictionary or has unknown keys.
    """
    if not isinstance(data, dict):
        raise ValueError(f"{what} must be an object, got {type(data).__name__}")
    try:
        return cls(**data)
    except TypeError as exc:
        raise ValueError(f"invalid {what}: {exc}") from exc
