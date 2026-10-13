"""Preprocessing and postprocessing helpers for object counting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence
import math
import re

import numpy as np
import torch
from PIL import Image, ImageOps


OBJECT_TYPE_ALIASES = {
    "aircraft": "airplane",
    "plane": "airplane",
    "planes": "airplane",
    "cars": "vehicle",
    "car": "vehicle",
    "truck": "vehicle",
    "trucks": "vehicle",
    "bus": "vehicle",
    "buses": "vehicle",
    "vehicles": "vehicle",
    "small-vehicle": "vehicle",
    "large-vehicle": "vehicle",
    "ships": "ship",
    "boats": "ship",
    "boat": "ship",
    "buildings": "building",
    "bridges": "bridge",
    "harbors": "harbor",
    "harbours": "harbor",
    "harbour": "harbor",
}


def normalize_object_type(value: str) -> str:
    """Normalize free-form object labels to the detector label convention."""
    normalized = re.sub(r"[\s_]+", "-", value.strip().lower())
    normalized = normalized.strip("-")
    return OBJECT_TYPE_ALIASES.get(normalized, normalized)


def parse_input_size(value: Any) -> tuple[int, int]:
    """Parse ``[height, width]`` or a scalar detector input size."""
    if isinstance(value, int):
        height = width = value
    elif (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == 2
    ):
        height, width = int(value[0]), int(value[1])
    else:
        raise ValueError("input_size must be an integer or [height, width]")
    if height <= 0 or width <= 0:
        raise ValueError("input_size values must be positive")
    return height, width


def load_image_tensor(
    image_path: str,
    input_size: tuple[int, int],
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Load an image as a normalized ``[1, 3, H, W]`` float tensor."""
    path = Path(image_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            original_size = image.size
            resized = image.resize(
                (input_size[1], input_size[0]),
                Image.Resampling.BILINEAR,
            )
            array = np.asarray(resized, dtype=np.float32).copy()
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read image '{path}': {error}") from error

    tensor = torch.from_numpy(array).permute(2, 0, 1).div_(255.0)
    return tensor.unsqueeze(0), original_size


def resolve_class_index(
    object_type: str,
    class_names: Sequence[str],
) -> int:
    """Return the class index for one normalized object type."""
    normalized = normalize_object_type(object_type)
    normalized_names = [normalize_object_type(name) for name in class_names]
    try:
        return normalized_names.index(normalized)
    except ValueError as error:
        raise ValueError(
            f"Unsupported object_type '{object_type}'. "
            f"Supported labels: {', '.join(class_names)}"
        ) from error


def decode_detector_output(
    raw_output: torch.Tensor,
    *,
    class_index: int,
    min_confidence: float,
    nms_iou_threshold: float,
    max_detections: int,
) -> list[Dict[str, Any]]:
    """Decode the compact detector's grid output into normalized boxes."""
    if raw_output.ndim != 4 or raw_output.shape[0] != 1:
        raise ValueError(
            "Detector output must have shape [1, channels, height, width]"
        )
    if raw_output.shape[1] <= 5 + class_index:
        raise ValueError("Detector output does not contain the requested class")

    _, _, grid_height, grid_width = raw_output.shape
    boxes = raw_output[0, :4].sigmoid()
    objectness = raw_output[0, 4].sigmoid()
    class_probability = raw_output[0, 5 + class_index].sigmoid()
    score_map = objectness * class_probability

    candidate_limit = min(
        max(max_detections * 5, max_detections),
        score_map.numel(),
    )
    scores, flat_indices = torch.topk(
        score_map.flatten(),
        k=candidate_limit,
    )

    detections: list[Dict[str, Any]] = []
    for score_tensor, flat_index_tensor in zip(scores, flat_indices):
        score = float(score_tensor.item())
        if score < min_confidence:
            continue
        flat_index = int(flat_index_tensor.item())
        row, column = divmod(flat_index, grid_width)
        offset_x, offset_y, width, height = (
            float(value)
            for value in boxes[:, row, column].tolist()
        )
        center_x = (column + offset_x) / grid_width
        center_y = (row + offset_y) / grid_height
        x1 = max(0.0, center_x - width / 2.0)
        y1 = max(0.0, center_y - height / 2.0)
        x2 = min(1.0, center_x + width / 2.0)
        y2 = min(1.0, center_y + height / 2.0)
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append({
            "bbox": [x1, y1, x2, y2],
            "confidence": score,
        })

    kept = non_max_suppression(detections, nms_iou_threshold)
    return kept[:max_detections]


def decode_detector_outputs(
    raw_output: torch.Tensor | Mapping[str, torch.Tensor],
    *,
    class_index: int,
    min_confidence: float,
    nms_iou_threshold: float,
    max_detections: int,
) -> list[Dict[str, Any]]:
    """Decode either legacy output or all feature-pyramid levels."""
    if isinstance(raw_output, torch.Tensor):
        return decode_detector_output(
            raw_output,
            class_index=class_index,
            min_confidence=min_confidence,
            nms_iou_threshold=nms_iou_threshold,
            max_detections=max_detections,
        )
    if not isinstance(raw_output, Mapping):
        raise TypeError("Detector output must be a tensor or a scale mapping")

    detections: list[Dict[str, Any]] = []
    for scale in ("p3", "p4", "p5"):
        if scale not in raw_output:
            raise ValueError(f"Detector output is missing scale '{scale}'")
        detections.extend(
            decode_detector_output(
                raw_output[scale],
                class_index=class_index,
                min_confidence=min_confidence,
                nms_iou_threshold=1.0,
                max_detections=max_detections,
            )
        )
    return non_max_suppression(detections, nms_iou_threshold)[:max_detections]


def non_max_suppression(
    detections: Iterable[Dict[str, Any]],
    iou_threshold: float,
) -> list[Dict[str, Any]]:
    """Apply class-specific non-maximum suppression."""
    ordered = sorted(
        detections,
        key=lambda item: float(item["confidence"]),
        reverse=True,
    )
    if not ordered:
        return []
    try:
        from torchvision.ops import nms

        boxes = torch.tensor(
            [item["bbox"] for item in ordered],
            dtype=torch.float32,
        )
        scores = torch.tensor(
            [float(item["confidence"]) for item in ordered],
            dtype=torch.float32,
        )
        kept_indices = nms(boxes, scores, float(iou_threshold)).tolist()
        return [ordered[int(index)] for index in kept_indices]
    except (ImportError, OSError, RuntimeError):
        pass
    kept: list[Dict[str, Any]] = []
    while ordered:
        current = ordered.pop(0)
        kept.append(current)
        ordered = [
            candidate
            for candidate in ordered
            if bbox_iou(current["bbox"], candidate["bbox"]) < iou_threshold
        ]
    return kept


def bbox_iou(first: Sequence[float], second: Sequence[float]) -> float:
    """Compute IoU for two normalized horizontal bounding boxes."""
    left = max(float(first[0]), float(second[0]))
    top = max(float(first[1]), float(second[1]))
    right = min(float(first[2]), float(second[2]))
    bottom = min(float(first[3]), float(second[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, float(first[2]) - float(first[0])) * max(
        0.0,
        float(first[3]) - float(first[1]),
    )
    second_area = max(0.0, float(second[2]) - float(second[0])) * max(
        0.0,
        float(second[3]) - float(second[1]),
    )
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def filter_detections_by_region(
    detections: Iterable[Dict[str, Any]],
    region: str,
) -> list[Dict[str, Any]]:
    """
    Filter boxes using common Chinese or English spatial expressions.

    The skeleton intentionally rejects unrecognized regional expressions
    instead of silently treating them as whole-image counting.
    """
    normalized = region.strip().lower()
    predicates = []

    if any(token in normalized for token in ("左", "left", "west")):
        predicates.append(lambda x, y: x <= 0.5)
    if any(token in normalized for token in ("右", "right", "east")):
        predicates.append(lambda x, y: x >= 0.5)
    if any(token in normalized for token in ("上", "top", "upper", "north")):
        predicates.append(lambda x, y: y <= 0.5)
    if any(
        token in normalized
        for token in ("下", "bottom", "lower", "south")
    ):
        predicates.append(lambda x, y: y >= 0.5)
    if any(
        token in normalized
        for token in ("中心", "中央", "中间", "center", "centre", "middle")
    ):
        predicates.append(
            lambda x, y: 1.0 / 3.0 <= x <= 2.0 / 3.0
            and 1.0 / 3.0 <= y <= 2.0 / 3.0
        )
    if not predicates:
        raise ValueError(
            f"Unsupported region expression '{region}'. "
            "Use left/right/top/bottom/center or corresponding Chinese terms."
        )

    filtered = []
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        center_x = (float(x1) + float(x2)) / 2.0
        center_y = (float(y1) + float(y2)) / 2.0
        if all(predicate(center_x, center_y) for predicate in predicates):
            filtered.append(detection)
    return filtered


def validate_detection(detection: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize one detector result to schema-compatible Python values."""
    bbox = detection.get("bbox")
    if not isinstance(bbox, Sequence) or len(bbox) != 4:
        raise ValueError("Each detection must contain a four-value bbox")
    normalized_bbox = [
        min(1.0, max(0.0, float(value)))
        for value in bbox
    ]
    if (
        normalized_bbox[2] <= normalized_bbox[0]
        or normalized_bbox[3] <= normalized_bbox[1]
    ):
        raise ValueError("Detection bbox must have positive area")

    confidence = float(detection.get("confidence", 0.0))
    if not math.isfinite(confidence):
        raise ValueError("Detection confidence must be finite")
    return {
        "bbox": normalized_bbox,
        "confidence": min(1.0, max(0.0, confidence)),
    }
