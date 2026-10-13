"""Shared vocabulary for user-facing attribute filters."""

from __future__ import annotations

import re


SUPPORTED_COLOR_FILTERS = (
    "red", "white", "blue", "black", "yellow", "green", "gray", "silver",
)

_COLOR_ALIASES = {
    "red": ("red", "红色", "红的"),
    "white": ("white", "白色", "白的"),
    "blue": ("blue", "蓝色", "蓝的"),
    "black": ("black", "黑色", "黑的"),
    "yellow": ("yellow", "黄色", "黄的"),
    "green": ("green", "绿色", "绿的"),
    "silver": ("silver", "银色", "银灰色"),
    "gray": ("gray", "grey", "灰色", "灰的"),
}


def extract_color(value: str) -> str | None:
    """Return the first supported color mentioned in Chinese or English text."""
    normalized = str(value).lower()
    for color, terms in _COLOR_ALIASES.items():
        for term in terms:
            if term.isascii():
                if re.search(rf"\b{re.escape(term)}\b", normalized):
                    return color
            elif term in normalized:
                return color
    return None
