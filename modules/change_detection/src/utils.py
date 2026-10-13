"""Utility functions for the change detection module."""

from __future__ import annotations

from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List
import base64

import numpy as np
from PIL import Image


CLASS_NAMES = {
    0: "background",
    1: "change",
}


def reject_unknown_inputs(inputs: Dict[str, Any], schema: Dict[str, Any]) -> None:
    """Reject undeclared input fields according to the module schema."""
    allowed = set(schema.get("properties", {}))
    unexpected = sorted(set(inputs) - allowed)
    if unexpected:
        raise ValueError(
            "Unexpected input field(s): " + ", ".join(unexpected)
        )


def parse_threshold(inputs: Dict[str, Any], default: float) -> float:
    """Return a validated confidence threshold."""
    value = inputs.get("confidence_threshold", default)
    if not isinstance(value, (int, float)):
        raise ValueError("confidence_threshold must be a number")
    threshold = float(value)
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("confidence_threshold must be between 0.0 and 1.0")
    return threshold


def parse_return_mask_image(inputs: Dict[str, Any]) -> bool:
    """Return the validated mask-image flag."""
    value = inputs.get("return_mask_image", True)
    if not isinstance(value, bool):
        raise ValueError("return_mask_image must be a boolean")
    return value


def parse_input_size(value: Any) -> tuple[int, int]:
    """Parse a ``[height, width]`` input size from configuration."""
    if value is None:
        return (256, 256)
    if (
        not isinstance(value, Iterable)
        or isinstance(value, (str, bytes))
    ):
        raise ValueError("input_size must be a two-item sequence")
    items = list(value)
    if len(items) != 2 or not all(isinstance(item, int) for item in items):
        raise ValueError("input_size must contain two integers")
    height, width = items
    if height <= 0 or width <= 0:
        raise ValueError("input_size values must be positive")
    return height, width


def load_rgb_image(path_value: Any, field_name: str, size: tuple[int, int]) -> np.ndarray:
    """Load an RGB image as a float32 HWC array in the ``[0, 1]`` range."""
    if not isinstance(path_value, str) or not path_value:
        raise ValueError(f"{field_name} must be a non-empty string path")
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} image not found: {path}")

    with Image.open(path) as image:
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        rgb = image.convert("RGB").resize((size[1], size[0]), resampling)
        array = np.asarray(rgb, dtype=np.float32) / 255.0
    return array


def mask_to_png_base64(mask: np.ndarray) -> str:
    """Encode a binary class mask as a visibly scaled grayscale PNG."""
    visible_mask = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255
    image = Image.fromarray(visible_mask, mode="L")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def summarize_classes(mask: np.ndarray) -> List[Dict[str, Any]]:
    """Return per-class pixel counts for the output schema."""
    return [
        {
            "id": class_id,
            "name": class_name,
            "pixel_count": int(np.count_nonzero(mask == class_id)),
        }
        for class_id, class_name in CLASS_NAMES.items()
    ]


def summarize_changed_objects(mask: np.ndarray) -> List[Dict[str, Any]]:
    """Return no typed objects because the binary student has no object class."""
    return []


def connected_component_boxes(binary_mask: np.ndarray) -> List[List[float]]:
    """Compute 4-neighbour connected-component boxes as ``[x1, y1, x2, y2]``."""
    height, width = binary_mask.shape
    visited = np.zeros((height, width), dtype=bool)
    boxes: List[List[float]] = []

    for y in range(height):
        for x in range(width):
            if visited[y, x] or not binary_mask[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            min_x = max_x = x
            min_y = max_y = y

            while stack:
                current_y, current_x = stack.pop()
                min_x = min(min_x, current_x)
                max_x = max(max_x, current_x)
                min_y = min(min_y, current_y)
                max_y = max(max_y, current_y)

                for next_y, next_x in (
                    (current_y - 1, current_x),
                    (current_y + 1, current_x),
                    (current_y, current_x - 1),
                    (current_y, current_x + 1),
                ):
                    if (
                        0 <= next_y < height
                        and 0 <= next_x < width
                        and not visited[next_y, next_x]
                        and binary_mask[next_y, next_x]
                    ):
                        visited[next_y, next_x] = True
                        stack.append((next_y, next_x))

            boxes.append([
                float(min_x),
                float(min_y),
                float(max_x + 1),
                float(max_y + 1),
            ])

    return boxes
