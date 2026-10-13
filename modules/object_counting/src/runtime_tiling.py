"""Memory-bounded sliding-window inference helpers for large images."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from PIL import Image, ImageOps


@dataclass(frozen=True)
class TileWindow:
    """One pixel-coordinate crop in the oriented source image."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


def inspect_oriented_image_size(image_path: str) -> tuple[int, int]:
    """Return image width and height after applying EXIF orientation."""
    path = Path(image_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    try:
        with Image.open(path) as source:
            return ImageOps.exif_transpose(source).size
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read image '{path}': {error}") from error


def plan_tile_windows(
    original_size: tuple[int, int],
    *,
    tile_size: int,
    overlap: float,
    max_tiles: int,
    region_bbox: Sequence[float] | None = None,
) -> list[TileWindow]:
    """Cover an image completely with deterministic overlapping square tiles."""
    width, height = original_size
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("tile_overlap must be in [0, 1)")
    if max_tiles <= 0:
        raise ValueError("max_tiles must be positive")
    origin_x = 0
    origin_y = 0
    region_width = width
    region_height = height
    if region_bbox is not None:
        left, top, right, bottom = [float(value) for value in region_bbox]
        origin_x = max(0, min(width - 1, int(math.floor(left * width))))
        origin_y = max(0, min(height - 1, int(math.floor(top * height))))
        region_right = max(origin_x + 1, min(width, int(math.ceil(right * width))))
        region_bottom = max(origin_y + 1, min(height, int(math.ceil(bottom * height))))
        region_width = region_right - origin_x
        region_height = region_bottom - origin_y
    stride = max(1, round(tile_size * (1.0 - overlap)))
    x_positions = [
        origin_x + value
        for value in _axis_positions(region_width, tile_size, stride)
    ]
    y_positions = [
        origin_y + value
        for value in _axis_positions(region_height, tile_size, stride)
    ]
    windows = [
        TileWindow(
            left,
            top,
            min(origin_x + region_width, left + tile_size),
            min(origin_y + region_height, top + tile_size),
        )
        for top in y_positions
        for left in x_positions
    ]
    if len(windows) > max_tiles:
        raise ValueError(
            f"Large image requires {len(windows)} tiles, exceeding max_tiles={max_tiles}"
        )
    return windows


def iter_tile_tensors(
    image_path: str,
    windows: Sequence[TileWindow],
    input_size: tuple[int, int],
) -> Iterator[tuple[torch.Tensor, TileWindow]]:
    """Yield one normalized detector tensor at a time without retaining all tiles."""
    path = Path(image_path).expanduser()
    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            for window in windows:
                crop = image.crop(
                    (window.left, window.top, window.right, window.bottom)
                )
                resized = crop.resize(
                    (input_size[1], input_size[0]),
                    Image.Resampling.BILINEAR,
                )
                array = np.asarray(resized, dtype=np.float32).copy()
                tensor = torch.from_numpy(array).permute(2, 0, 1).div_(255.0)
                yield tensor.unsqueeze(0), window
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read image '{path}': {error}") from error


def remap_tile_detections(
    detections: Sequence[dict[str, object]],
    window: TileWindow,
    original_size: tuple[int, int],
) -> list[dict[str, object]]:
    """Map tile-normalized boxes into normalized full-image coordinates."""
    image_width, image_height = original_size
    remapped: list[dict[str, object]] = []
    for detection in detections:
        box = detection["bbox"]
        if not isinstance(box, Sequence) or len(box) != 4:
            raise ValueError("Tile detection bbox must contain four values")
        left, top, right, bottom = [float(value) for value in box]
        remapped.append({
            **detection,
            "bbox": [
                (window.left + left * window.width) / image_width,
                (window.top + top * window.height) / image_height,
                (window.left + right * window.width) / image_width,
                (window.top + bottom * window.height) / image_height,
            ],
        })
    return remapped


def _axis_positions(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    positions = list(range(0, length - tile_size + 1, stride))
    final = length - tile_size
    if positions[-1] != final:
        positions.append(final)
    return positions
