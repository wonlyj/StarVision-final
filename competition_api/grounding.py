"""Whole-image direction, crop inputs and normalized coordinate recovery."""

from __future__ import annotations

import math
import re


_NAMES = {
    "top left":"top_left", "upper left":"top_left", "top right":"top_right", "upper right":"top_right",
    "bottom left":"bottom_left", "lower left":"bottom_left", "bottom right":"bottom_right", "lower right":"bottom_right",
    "left":"left", "right":"right", "middle left":"left", "middle right":"right",
    "top":"top", "upper":"top", "bottom":"bottom", "lower":"bottom",
    "center":"center", "centre":"center", "middle":"center",
}
_ABSOLUTE = re.compile(
    r"\b(?:(?:located|situated|positioned)\s+)?(?:in|at|on|above|below|towards?)\s+(?:the\s+)?(?P<position>"
    + "|".join(re.escape(name).replace(r"\ ", r"[\s_-]+") for name in sorted(_NAMES, key=len, reverse=True))
    + r")(?:[-\s]*hand)?(?:\s+(?:side|area|part|corner|section|half|portion|region))?"
      r"\s+of\s+(?:(?:the|this)\s+)?(?:image|scene|picture|frame|photograph)\b", re.I,
)


def image_region(expression: str) -> str | None:
    regions = {_NAMES[re.sub(r"[\s_-]+", " ", match["position"].lower())] for match in _ABSOLUTE.finditer(expression)}
    return next(iter(regions)) if len(regions) == 1 else None


def crop_expression(expression: str) -> str:
    """Remove whole-frame directions only; reference-object relations stay intact."""
    result = _ABSOLUTE.sub("", expression)
    result = re.sub(r"\s+([,.;])", r"\1", result)
    return " ".join(result.split()).strip(" ,.;") or expression


def search_window(region: str, size: tuple[int,int]) -> tuple[int,int,int,int]:
    width,height = size
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")
    if region not in set(_NAMES.values()):
        raise ValueError("Unknown absolute region")
    x1,y1,x2,y2 = 0,0,width,height
    if "left" in region:
        x2 = math.ceil(width * .6)
    elif "right" in region:
        x1 = math.floor(width * .4)
    if "top" in region:
        y2 = math.ceil(height * .6)
    elif "bottom" in region:
        y1 = math.floor(height * .4)
    if region == "center":
        x1,y1,x2,y2 = math.floor(width*.2),math.floor(height*.2),math.ceil(width*.8),math.ceil(height*.8)
    return x1,y1,x2,y2


def map_window_box(bbox, window, image_size):
    """Return whole-image normalized xyxy after a real crop inference."""
    width,height = image_size
    x1,y1,x2,y2 = window
    if width <= 0 or height <= 0 or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Invalid crop dimensions")
    if len(bbox) != 4 or not all(math.isfinite(float(v)) and 0 <= v <= 1 for v in bbox) or not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
        raise ValueError("Invalid crop prediction")
    return [(x1 + bbox[0]*(x2-x1))/width, (y1 + bbox[1]*(y2-y1))/height,
            (x1 + bbox[2]*(x2-x1))/width, (y1 + bbox[3]*(y2-y1))/height]
