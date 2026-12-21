"""Small shared widgets: help icons and the Re-override badge."""

from __future__ import annotations

from typing import Any

from nicegui import ui

RE_BADGE_TOOLTIP = (
    "Results are force coefficients at the simulated Re: fine for ranking "
    "designs and bluff-body loads, not for absolute drag, lift/drag or stall. "
    "See Numerics > About Re override in the editor."
)


def help_icon(text: str) -> ui.icon:
    """Creates a small help icon that shows ``text`` on hover.

    Args:
        text: The explanation.

    Returns:
        The icon.
    """
    icon = ui.icon("help_outline", size="xs").classes("text-gray-500 cursor-help")
    with icon:
        ui.tooltip(text).classes("text-sm max-w-xs")
    return icon


def with_help(widget: Any, text: str) -> Any:
    """Appends a help icon to an input or select.

    Args:
        widget: A NiceGUI input element with an ``append`` slot.
        text: The explanation; nothing is added when empty.

    Returns:
        ``widget``.
    """
    if text:
        with widget.add_slot("append"):
            help_icon(text)
    return widget


def re_badge(note: str) -> ui.badge:
    """Creates the warning badge of an active Re override.

    Args:
        note: One-line description from ``forms.re_override_note``.

    Returns:
        The badge, with the override explanation as tooltip.
    """
    badge = ui.badge(note, color="warning").props("outline").classes("text-sm")
    with badge:
        ui.tooltip(RE_BADGE_TOOLTIP).classes("text-sm max-w-xs")
    return badge


__all__ = ["RE_BADGE_TOOLTIP", "help_icon", "re_badge", "with_help"]
