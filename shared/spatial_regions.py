"""Shared coarse image-region vocabulary for normalized spatial filters."""

from __future__ import annotations

import re


_COMPLEX_RELATION_PATTERN = re.compile(
    r"\b(?:below|under(?:neath)?|beneath|above|over|next\s+to|beside|"
    r"adjacent\s+to|right\s+of|left\s+of|(?:on|to)\s+the\s+"
    r"(?:(?:upper|lower|top|bottom)[-\s]+)?(?:left|right)\s+side\s+of|"
    r"in\s+front\s+of|behind|between|around|near|inside|within|"
    r"outside|surrounded\s+by|touching)\b|"
    r"(?:下方|上方|旁边|附近|相邻|之间|内部|外部|前面|后面|围绕)",
    flags=re.IGNORECASE,
)


def contains_complex_spatial_relation(value: str) -> bool:
    """Return whether text needs reference-aware spatial reasoning."""
    return _COMPLEX_RELATION_PATTERN.search(str(value)) is not None


def extract_coarse_region_bbox(value: str) -> list[float] | None:
    """Extract an explicit quadrant or center region from Chinese or English text."""
    normalized = str(value).lower()
    regions = (
        (
            ("bottom right", "lower right", "右下", "右下角"),
            [0.5, 0.5, 1.0, 1.0],
        ),
        (
            ("bottom left", "lower left", "左下", "左下角"),
            [0.0, 0.5, 0.5, 1.0],
        ),
        (
            ("top right", "upper right", "右上", "右上角"),
            [0.5, 0.0, 1.0, 0.5],
        ),
        (
            ("top left", "upper left", "左上", "左上角"),
            [0.0, 0.0, 0.5, 0.5],
        ),
        (
            (
                "center area",
                "central area",
                "middle area",
                "中央区域",
                "中部区域",
            ),
            [0.25, 0.25, 0.75, 0.75],
        ),
    )
    for aliases, bbox in regions:
        if any(alias in normalized for alias in aliases):
            return list(bbox)
    return None
