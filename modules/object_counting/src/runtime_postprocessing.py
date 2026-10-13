"""Deployment-only filters layered after the frozen detector decoder."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import numpy as np
from PIL import Image, ImageOps

from shared.attribute_filters import SUPPORTED_COLOR_FILTERS


def suppress_nested_detections(
    detections: Iterable[Dict[str, Any]],
    *,
    containment_threshold: float = 0.8,
) -> list[Dict[str, Any]]:
    """Remove lower-confidence boxes mostly contained by a kept box."""
    ordered = sorted(
        detections,
        key=lambda item: float(item["confidence"]),
        reverse=True,
    )
    kept: list[Dict[str, Any]] = []
    for candidate in ordered:
        if all(
            _bbox_containment(candidate["bbox"], item["bbox"])
            < containment_threshold
            for item in kept
        ):
            kept.append(candidate)
    return kept


def filter_detections_by_bbox(
    detections: Iterable[Dict[str, Any]],
    region_bbox: Sequence[float],
) -> list[Dict[str, Any]]:
    """Keep detections whose centers fall inside a normalized region bbox."""
    left, top, right, bottom = [float(value) for value in region_bbox]
    return [
        detection
        for detection in detections
        if left <= (
            float(detection["bbox"][0]) + float(detection["bbox"][2])
        ) / 2 <= right
        and top <= (
            float(detection["bbox"][1]) + float(detection["bbox"][3])
        ) / 2 <= bottom
    ]


def filter_detections_by_color(
    detections: Iterable[Dict[str, Any]],
    image_path: str,
    color: str,
    *,
    min_fraction: float = 0.2,
) -> list[Dict[str, Any]]:
    """Compatibility wrapper that thresholds continuous color scores."""
    return [
        detection
        for detection in score_detections_by_color(
            detections,
            image_path,
            color,
        )
        if float(detection["color_confidence"]) >= min_fraction
    ]


def score_detections_by_color(
    detections: Iterable[Dict[str, Any]],
    image_path: str,
    color: str,
) -> list[Dict[str, Any]]:
    """Attach soft color and fused confidence scores using the source pixels."""
    normalized = str(color).strip().lower()
    if normalized not in SUPPORTED_COLOR_FILTERS:
        raise ValueError(f"Unsupported color filter '{color}'")
    with Image.open(Path(image_path).expanduser()) as source:
        image = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    height, width = image.shape[:2]
    scored: list[Dict[str, Any]] = []
    for detection in detections:
        left, top, right, bottom = [float(v) for v in detection["bbox"]]
        inset_x = (right - left) * 0.15
        inset_y = (bottom - top) * 0.15
        x1 = max(0, min(width - 1, int((left + inset_x) * width)))
        y1 = max(0, min(height - 1, int((top + inset_y) * height)))
        x2 = max(x1 + 1, min(width, int(math.ceil((right - inset_x) * width))))
        y2 = max(y1 + 1, min(height, int(math.ceil((bottom - inset_y) * height))))
        crop = image[y1:y2, x1:x2]
        color_confidence = _soft_color_score(crop, normalized) if crop.size else 0.0
        detector_confidence = float(detection["confidence"])
        combined_confidence = math.sqrt(
            max(0.0, detector_confidence) * max(0.0, color_confidence)
        )
        scored.append({
            **detection,
            "color_confidence": round(color_confidence, 6),
            "combined_confidence": round(combined_confidence, 6),
        })
    return scored


def _bbox_containment(first: Sequence[float], second: Sequence[float]) -> float:
    left = max(float(first[0]), float(second[0]))
    top = max(float(first[1]), float(second[1]))
    right = min(float(first[2]), float(second[2]))
    bottom = min(float(first[3]), float(second[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, float(first[2]) - float(first[0])) * max(
        0.0, float(first[3]) - float(first[1])
    )
    second_area = max(0.0, float(second[2]) - float(second[0])) * max(
        0.0, float(second[3]) - float(second[1])
    )
    smaller = min(first_area, second_area)
    return intersection / smaller if smaller > 0 else 0.0


def _color_fraction(rgb: np.ndarray, color: str) -> float:
    values = rgb.astype(np.float32)
    red, green, blue = values[..., 0], values[..., 1], values[..., 2]
    maximum = values.max(axis=2)
    minimum = values.min(axis=2)
    chroma = maximum - minimum
    if color == "red":
        selected = (red >= 90) & (red >= green * 1.25) & (red >= blue * 1.25)
    elif color == "blue":
        selected = (blue >= 80) & (blue >= red * 1.2) & (blue >= green * 1.15)
    elif color == "green":
        selected = (green >= 70) & (green >= red * 1.15) & (green >= blue * 1.15)
    elif color == "yellow":
        selected = (red >= 120) & (green >= 100) & (blue <= minimum + 35)
    elif color == "white":
        selected = (minimum >= 165) & (chroma <= 45)
    elif color == "black":
        selected = maximum <= 70
    elif color == "gray":
        selected = (maximum >= 65) & (maximum <= 185) & (chroma <= 30)
    else:  # silver
        selected = (maximum >= 130) & (minimum <= 235) & (chroma <= 40)
    return float(selected.mean())


def _soft_color_score(rgb: np.ndarray, color: str) -> float:
    """Return a robust [0, 1] score from soft HSV-like pixel membership."""
    values = rgb.astype(np.float32) / 255.0
    red, green, blue = values[..., 0], values[..., 1], values[..., 2]
    maximum = values.max(axis=2)
    minimum = values.min(axis=2)
    delta = maximum - minimum
    saturation = np.divide(
        delta,
        maximum,
        out=np.zeros_like(delta),
        where=maximum > 1e-6,
    )
    hue = np.zeros_like(maximum)
    active = delta > 1e-6
    red_max = active & (maximum == red)
    green_max = active & (maximum == green)
    blue_max = active & (maximum == blue)
    hue[red_max] = np.mod(
        (green[red_max] - blue[red_max]) / delta[red_max],
        6.0,
    )
    hue[green_max] = (
        (blue[green_max] - red[green_max]) / delta[green_max] + 2.0
    )
    hue[blue_max] = (
        (red[blue_max] - green[blue_max]) / delta[blue_max] + 4.0
    )
    hue /= 6.0

    if color in {"red", "yellow", "green", "blue"}:
        centers = {"red": 0.0, "yellow": 1 / 6, "green": 1 / 3, "blue": 2 / 3}
        tolerances = {"red": 0.10, "yellow": 0.10, "green": 0.16, "blue": 0.16}
        distance = np.abs(hue - centers[color])
        if color == "red":
            distance = np.minimum(distance, 1.0 - distance)
        membership = np.clip(1.0 - distance / tolerances[color], 0.0, 1.0)
        membership *= np.clip(saturation / 0.35, 0.0, 1.0)
        membership *= np.clip(maximum / 0.30, 0.0, 1.0)
    elif color == "white":
        membership = np.clip((maximum - 0.55) / 0.35, 0.0, 1.0)
        membership *= np.clip((0.35 - saturation) / 0.35, 0.0, 1.0)
    elif color == "black":
        membership = np.clip((0.35 - maximum) / 0.35, 0.0, 1.0)
    elif color == "gray":
        membership = np.clip((0.30 - saturation) / 0.30, 0.0, 1.0)
        membership *= np.clip(1.0 - np.abs(maximum - 0.45) / 0.35, 0.0, 1.0)
    else:  # silver
        membership = np.clip((0.28 - saturation) / 0.28, 0.0, 1.0)
        membership *= np.clip((maximum - 0.45) / 0.40, 0.0, 1.0)

    flattened = membership.reshape(-1)
    top_count = max(1, int(math.ceil(flattened.size * 0.25)))
    top_mean = float(np.partition(flattened, -top_count)[-top_count:].mean())
    return min(1.0, max(0.0, 0.75 * top_mean + 0.25 * float(flattened.mean())))
