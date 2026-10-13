"""Input and geometric helpers for visual grounding."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence
import math

import torch
from PIL import Image, ImageOps


def inspect_image(image_path: str) -> tuple[int, int]:
    """Validate one image path and return its original ``(width, height)``."""
    path = Path(image_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source)
            image.verify()
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source)
            return image.size
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read image '{path}': {error}") from error


def extract_visual_features(encoder_output: Any) -> torch.Tensor:
    """Extract the feature tensor from the shared encoder contract."""
    if not isinstance(encoder_output, Dict):
        raise TypeError("Shared vision encoder must return a dictionary")
    if "features" not in encoder_output:
        raise ValueError(
            "Shared vision encoder output is missing 'features'"
        )
    features = encoder_output["features"]
    if isinstance(features, torch.Tensor):
        return features
    try:
        return torch.as_tensor(features)
    except (TypeError, ValueError) as error:
        raise TypeError(
            "Shared vision encoder features must be tensor-compatible"
        ) from error


def normalize_bbox(values: Sequence[Any]) -> list[float]:
    """Clip and validate an HBB in normalized ``[x1, y1, x2, y2]`` form."""
    if not isinstance(values, Sequence) or len(values) != 4:
        raise ValueError("bbox must contain exactly four values")
    bbox = [float(value) for value in values]
    if any(not math.isfinite(value) for value in bbox):
        raise ValueError("bbox values must be finite")
    bbox = [min(1.0, max(0.0, value)) for value in bbox]
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError("bbox must have positive area after clipping")
    return bbox


def oriented_corners_to_horizontal(
    corners: Sequence[Any],
) -> list[float]:
    """Convert eight normalized OBB corner coordinates to a clipped HBB."""
    if not isinstance(corners, Sequence) or len(corners) != 8:
        raise ValueError("oriented corners must contain eight values")
    coordinates = [float(value) for value in corners]
    xs = coordinates[0::2]
    ys = coordinates[1::2]
    return normalize_bbox([min(xs), min(ys), max(xs), max(ys)])
