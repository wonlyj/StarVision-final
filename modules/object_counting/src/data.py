"""Dataset conversion and loading utilities for object-counting training."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence
import hashlib
import json
import logging
import math
import random
import re

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from modules.object_counting.src.model import DEFAULT_CLASS_NAMES
from modules.object_counting.src.utils import bbox_iou, normalize_object_type, parse_input_size


logger = logging.getLogger(__name__)


MODULE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def convert_vrsbench_split(
    dataset_root: str | Path,
    split: str,
    output_path: str | Path,
    *,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    max_images: Optional[int] = None,
    include_empty: bool = True,
) -> Dict[str, Any]:
    """
    Convert one VRSBench annotation split to an image-level detection manifest.

    Each JSONL record contains one image and all valid object boxes for that
    image. Bounding boxes are normalized ``xyxy`` coordinates clipped to
    ``[0, 1]``.
    """
    root = Path(dataset_root).expanduser()
    if not root.is_absolute():
        root = (PROJECT_ROOT / root).resolve()
    annotations_dir = root / f"Annotations_{split}"
    images_dir = root / f"Images_{split}"
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"VRSBench annotations not found: {annotations_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"VRSBench images not found: {images_dir}")

    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)

    normalized_class_names = [normalize_object_type(name) for name in class_names]
    annotation_files = sorted(
        path for path in annotations_dir.rglob("*.json") if path.is_file()
    )
    if not annotation_files:
        raise ValueError(
            f"No VRSBench annotation JSON files found under: {annotations_dir}"
        )
    if max_images is not None:
        annotation_files = annotation_files[: int(max_images)]

    stats: Counter[str] = Counter(annotation_files=len(annotation_files))
    class_counter: Counter[str] = Counter()
    records: list[Dict[str, Any]] = []
    records_by_image: dict[str, Dict[str, Any]] = {}
    duplicate_groups: dict[str, Dict[str, Any]] = {}

    for annotation_path in annotation_files:
        stats["images_seen"] += 1
        annotation_bytes = annotation_path.read_bytes()
        data = json.loads(annotation_bytes.decode("utf-8"))
        image_name = str(data.get("image") or f"{annotation_path.stem}.png")
        image_path = resolve_vrsbench_image_path(root, images_dir, image_name)
        if not image_path.is_file():
            stats["missing_images"] += 1
            continue

        boxes: list[list[float]] = []
        labels: list[int] = []
        object_classes: list[str] = []
        for obj in data.get("objects", []):
            if obj.get("flag"):
                stats["skipped_flag"] += 1
                continue
            obj_cls = normalize_object_type(str(obj.get("obj_cls", "")))
            if obj_cls not in normalized_class_names:
                stats["skipped_unknown_class"] += 1
                continue
            bbox = object_to_hbb(obj)
            if bbox is None:
                stats["skipped_invalid_box"] += 1
                continue
            boxes.append(bbox)
            labels.append(normalized_class_names.index(obj_cls))
            object_classes.append(obj_cls)

        if boxes or include_empty:
            annotation_key = (
                annotation_path.relative_to(annotations_dir)
                .with_suffix("")
                .as_posix()
            )
            annotation_source = annotation_path.relative_to(annotations_dir).as_posix()
            record = {
                "sample_id": f"vrsbench/{split}/{annotation_key}",
                "dataset": "VRSBench",
                "split": split,
                "image": image_path.relative_to(root).as_posix(),
                "width": None,
                "height": None,
                "boxes": boxes,
                "labels": labels,
                "object_classes": object_classes,
                "scores": [1.0 for _ in boxes],
                "is_soft": False,
                "source": "vrsbench_hard_labels",
                "source_annotations": [annotation_source],
                "source_annotation_sha256": [
                    hashlib.sha256(annotation_bytes).hexdigest()
                ],
            }
            image_key = str(record["image"])
            existing = records_by_image.get(image_key)
            if existing is not None:
                first_source = existing["source_annotations"][0]
                target_sha256 = _detection_target_sha256(record)
                if not _same_detection_targets(existing, record):
                    raise ValueError(
                        "conflicting annotations for image "
                        f"'{image_key}': {first_source} != {annotation_source}"
                    )
                existing["source_annotations"].append(annotation_source)
                existing["source_annotation_sha256"].append(
                    hashlib.sha256(annotation_bytes).hexdigest()
                )
                stats["duplicate_image_annotations_collapsed"] += 1
                duplicate_groups[image_key] = {
                    "image": image_key,
                    "target_sha256": target_sha256,
                    "source_annotations": list(existing["source_annotations"]),
                    "source_annotation_sha256": list(
                        existing["source_annotation_sha256"]
                    ),
                }
                continue

            records.append(record)
            records_by_image[image_key] = record
            stats["images_written"] += 1
            stats["objects_written"] += len(boxes)
            class_counter.update(object_classes)

    stats["duplicate_image_groups"] = len(duplicate_groups)
    stats["duplicate_image_annotations_collapsed"] += 0

    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    result = {
        "dataset_root": str(root),
        "split": split,
        "manifest": str(output),
        "records": len(records),
        "stats": dict(stats),
        "class_counts": dict(class_counter),
        "duplicate_image_groups": [
            duplicate_groups[key] for key in sorted(duplicate_groups)
        ],
    }
    logger.info("Converted VRSBench %s manifest: %s", split, result)
    return result


def _same_detection_targets(
    first: Dict[str, Any],
    second: Dict[str, Any],
) -> bool:
    return all(
        first.get(field) == second.get(field)
        for field in ("boxes", "labels", "object_classes", "scores")
    )


def _detection_target_sha256(record: Dict[str, Any]) -> str:
    payload = {
        field: record.get(field)
        for field in ("boxes", "labels", "object_classes", "scores")
    }
    serialized = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def resolve_vrsbench_image_path(
    root: Path,
    images_dir: Path,
    image_name: str,
) -> Path:
    """Resolve VRSBench image paths across flat and one-level nested layouts."""
    image_leaf = Path(image_name).name
    candidates = [
        images_dir / image_leaf,
        images_dir / images_dir.name / image_leaf,
        root / image_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def object_to_hbb(obj: Dict[str, Any]) -> Optional[list[float]]:
    """Convert one VRSBench object annotation to clipped normalized HBB."""
    raw_corner = obj.get("obj_corner")
    if isinstance(raw_corner, Sequence) and not isinstance(raw_corner, (str, bytes)):
        if len(raw_corner) == 8:
            xs = [float(raw_corner[index]) for index in range(0, 8, 2)]
            ys = [float(raw_corner[index]) for index in range(1, 8, 2)]
            return clip_box([min(xs), min(ys), max(xs), max(ys)])

    raw_coord = obj.get("obj_coord")
    if isinstance(raw_coord, Sequence) and not isinstance(raw_coord, (str, bytes)):
        if len(raw_coord) == 4:
            return clip_box([float(value) for value in raw_coord])
    return None


def clip_box(values: Sequence[float], *, min_size: float = 1e-5) -> Optional[list[float]]:
    """Clip one normalized xyxy box and reject degenerate boxes."""
    if len(values) != 4 or not all(math.isfinite(float(value)) for value in values):
        return None
    x1, y1, x2, y2 = [float(value) for value in values]
    left = min(1.0, max(0.0, min(x1, x2)))
    top = min(1.0, max(0.0, min(y1, y2)))
    right = min(1.0, max(0.0, max(x1, x2)))
    bottom = min(1.0, max(0.0, max(y1, y2)))
    if right - left < min_size or bottom - top < min_size:
        return None
    return [left, top, right, bottom]


def _rotate_boxes_quarter_turns(
    boxes: torch.Tensor,
    turns: int,
) -> torch.Tensor:
    """Rotate normalized xyxy boxes counter-clockwise without repeated views."""
    normalized_turns = int(turns) % 4
    if boxes.numel() == 0 or normalized_turns == 0:
        return boxes.reshape(-1, 4).contiguous()

    column_orders = {
        1: (1, 2, 3, 0),
        2: (2, 3, 0, 1),
        3: (3, 0, 1, 2),
    }
    inverted_columns = {
        1: (1, 3),
        2: (0, 1, 2, 3),
        3: (0, 2),
    }
    rotated = boxes[:, column_orders[normalized_turns]].contiguous()
    columns = inverted_columns[normalized_turns]
    rotated[:, columns] = 1.0 - rotated[:, columns]
    return rotated.contiguous()


def load_manifest(path: str | Path) -> list[Dict[str, Any]]:
    """Load a JSONL detection manifest."""
    manifest = Path(path).expanduser()
    if not manifest.is_file():
        raise FileNotFoundError(f"Detection manifest not found: {manifest}")
    records: list[Dict[str, Any]] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in manifest {manifest}:{line_number}: {error}"
                ) from error
            records.append(validate_manifest_record(record, manifest, line_number))
    index_records_by_image(records, context=f"manifest {manifest}")
    sample_ids = [
        str(record.get("sample_id", "")).strip()
        for record in records
        if "sample_id" in record
    ]
    if any(not sample_id for sample_id in sample_ids):
        raise ValueError(f"manifest {manifest} contains an empty sample_id")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"manifest {manifest} contains duplicate sample_id values")
    return records


def validate_manifest_record(
    record: Dict[str, Any],
    manifest: Optional[Path] = None,
    line_number: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate and normalize one detection manifest record."""
    location = (
        f"{manifest}:{line_number}" if manifest is not None and line_number else "record"
    )
    if "image" not in record:
        raise ValueError(f"{location} missing required field 'image'")
    image = str(record["image"]).replace("\\", "/").strip()
    if not image:
        raise ValueError(f"{location} has an empty image path")
    boxes = record.get("boxes", [])
    labels = record.get("labels", [])
    scores = record.get("scores", [1.0 for _ in boxes])
    if len(boxes) != len(labels) or len(scores) != len(labels):
        raise ValueError(f"{location} boxes, labels, and scores lengths differ")

    normalized_boxes: list[list[float]] = []
    normalized_labels: list[int] = []
    normalized_scores: list[float] = []
    for box, label, score in zip(boxes, labels, scores):
        clipped = clip_box(box)
        if clipped is None:
            continue
        normalized_boxes.append(clipped)
        normalized_labels.append(int(label))
        normalized_scores.append(min(1.0, max(0.0, float(score))))

    normalized = dict(record)
    normalized["image"] = image
    normalized["boxes"] = normalized_boxes
    normalized["labels"] = normalized_labels
    normalized["scores"] = normalized_scores
    normalized["is_soft"] = bool(record.get("is_soft", False))
    return normalized


def index_records_by_image(
    records: Sequence[Dict[str, Any]],
    *,
    context: str,
) -> Dict[str, Dict[str, Any]]:
    """Index image-level records while refusing silent key replacement."""
    indexed: Dict[str, Dict[str, Any]] = {}
    for index, record in enumerate(records):
        key = str(record.get("image", "")).replace("\\", "/").strip()
        if not key:
            raise ValueError(f"{context} record {index} has an empty image key")
        if key in indexed:
            raise ValueError(f"{context} contains duplicate image key '{key}'")
        indexed[key] = record
    return indexed


def summarize_manifest(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Return explicit image-level manifest cardinality evidence."""
    image_index = index_records_by_image(records, context="manifest audit")
    sample_ids = {
        str(record.get("sample_id", "")).strip()
        for record in records
        if str(record.get("sample_id", "")).strip()
    }
    return {
        "manifest_rows": len(records),
        "unique_images": len(image_index),
        "unique_sample_ids": len(sample_ids),
    }


def merge_manifests(
    hard_manifest: str | Path,
    teacher_manifest: Optional[str | Path],
) -> list[Dict[str, Any]]:
    """Load hard labels and optional teacher pseudo labels into one record list."""
    records = load_manifest(hard_manifest)
    if teacher_manifest:
        teacher_records = load_manifest(teacher_manifest)
        for record in teacher_records:
            record["is_soft"] = True
            record.setdefault("source", "teacher_pseudo_labels")
        records.extend(teacher_records)
    return records


def write_manifest(
    records: Sequence[Dict[str, Any]],
    path: str | Path,
) -> Path:
    """Write records as stable UTF-8 JSONL without touching source datasets."""
    output = Path(path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return output


def split_records_by_image(
    records: Sequence[Dict[str, Any]],
    *,
    dev_fraction: float,
    seed: int,
) -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    """Split records deterministically while keeping each image in one split."""
    fraction = float(dev_fraction)
    if not 0.0 <= fraction < 1.0:
        raise ValueError("dev_fraction must be in [0, 1)")

    grouped: dict[str, list[Dict[str, Any]]] = {}
    for record in records:
        image = str(record.get("image", "")).replace("\\", "/").strip()
        if not image:
            raise ValueError("Each record must contain a non-empty image path")
        grouped.setdefault(image, []).append(record)

    image_keys = sorted(grouped)
    if not image_keys or fraction == 0.0:
        return [record for key in image_keys for record in grouped[key]], []

    shuffled = list(image_keys)
    random.Random(int(seed)).shuffle(shuffled)
    dev_size = max(1, int(round(len(shuffled) * fraction)))
    dev_size = min(dev_size, max(1, len(shuffled) - 1))
    dev_images = set(shuffled[:dev_size])
    train_records = [
        record
        for key in image_keys
        if key not in dev_images
        for record in grouped[key]
    ]
    dev_records = [
        record
        for key in image_keys
        if key in dev_images
        for record in grouped[key]
    ]
    return train_records, dev_records


def build_class_balanced_sample_weights(
    records: Sequence[Dict[str, Any]],
    *,
    num_classes: int,
) -> list[float]:
    """Return inverse-sqrt image-frequency weights for long-tail sampling."""
    frequencies = Counter[int]()
    record_classes: list[set[int]] = []
    for record in records:
        labels = {
            int(label)
            for label in record.get("labels", [])
            if 0 <= int(label) < int(num_classes)
        }
        record_classes.append(labels)
        frequencies.update(labels)
    weights = []
    for labels in record_classes:
        if not labels:
            weights.append(1.0)
            continue
        weights.append(max(1.0 / math.sqrt(frequencies[label]) for label in labels))
    mean_weight = sum(weights) / max(1, len(weights))
    return [weight / max(mean_weight, 1e-12) for weight in weights]


def attach_teacher_targets(
    hard_records: Sequence[Dict[str, Any]],
    teacher_records: Sequence[Dict[str, Any]],
    *,
    confidence_threshold: float,
    min_match_iou: float = 0.3,
) -> tuple[list[Dict[str, Any]], Dict[str, int]]:
    """Attach filtered teacher outputs to hard samples without duplication."""
    threshold = float(confidence_threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("teacher confidence_threshold must be in [0, 1]")
    if not 0.0 <= float(min_match_iou) <= 1.0:
        raise ValueError("teacher min_match_iou must be in [0, 1]")

    def image_key(record: Dict[str, Any]) -> str:
        return str(record.get("image", "")).replace("\\", "/").strip()

    teacher_by_image = index_records_by_image(
        teacher_records,
        context="teacher manifest",
    )
    attached: list[Dict[str, Any]] = []
    audit = {
        "hard_images": len(hard_records),
        "teacher_images_matched": 0,
        "teacher_boxes_kept": 0,
        "teacher_boxes_filtered": 0,
        "teacher_boxes_unmatched": 0,
    }
    for hard_record in hard_records:
        record = dict(hard_record)
        teacher = teacher_by_image.get(image_key(hard_record))
        if teacher is not None:
            audit["teacher_images_matched"] += 1
            boxes: list[list[float]] = []
            labels: list[int] = []
            scores: list[float] = []
            for box, label, score in zip(
                teacher.get("boxes", []),
                teacher.get("labels", []),
                teacher.get("scores", []),
            ):
                if float(score) < threshold:
                    audit["teacher_boxes_filtered"] += 1
                    continue
                clipped = clip_box(box)
                if clipped is None:
                    audit["teacher_boxes_filtered"] += 1
                    continue
                matched = any(
                    int(hard_label) == int(label)
                    and bbox_iou(clipped, hard_box) >= float(min_match_iou)
                    for hard_box, hard_label in zip(
                        hard_record.get("boxes", []),
                        hard_record.get("labels", []),
                    )
                )
                if not matched:
                    audit["teacher_boxes_unmatched"] += 1
                    continue
                boxes.append(clipped)
                labels.append(int(label))
                scores.append(float(score))
                audit["teacher_boxes_kept"] += 1
            record["teacher_boxes"] = boxes
            record["teacher_labels"] = labels
            record["teacher_scores"] = scores
        attached.append(record)
    return attached, audit


def validate_teacher_provenance(
    teacher_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Validate consistent teacher identity, license, and checkpoint digest."""
    if not teacher_records:
        raise ValueError("teacher manifest contains no records")
    required = (
        "teacher_name",
        "teacher_version",
        "teacher_license",
        "checkpoint_sha256",
    )
    first = teacher_records[0].get("teacher")
    if not isinstance(first, dict):
        raise ValueError("teacher manifest is missing provenance metadata")
    provenance = {key: str(first.get(key, "")).strip() for key in required}
    if any(not value or value.lower() == "unknown" for value in provenance.values()):
        raise ValueError("teacher provenance contains empty or unknown fields")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", provenance["checkpoint_sha256"]):
        raise ValueError("teacher checkpoint_sha256 must contain 64 hex characters")
    for record in teacher_records[1:]:
        metadata = record.get("teacher")
        if not isinstance(metadata, dict) or any(
            str(metadata.get(key, "")).strip() != provenance[key]
            for key in required
        ):
            raise ValueError("teacher provenance is inconsistent across records")
    return provenance


class DetectionManifestDataset(Dataset):
    """Torch dataset for image-level detection manifests."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        *,
        dataset_root: str | Path,
        input_size: int | Sequence[int],
        class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
        max_samples: Optional[int] = None,
        augmentation: Optional[Dict[str, Any]] = None,
        augmentation_seed: int = 42,
    ) -> None:
        self.dataset_root = Path(dataset_root).expanduser()
        if not self.dataset_root.is_absolute():
            self.dataset_root = (PROJECT_ROOT / self.dataset_root).resolve()
        self.input_size = parse_input_size(input_size)
        self.class_names = tuple(class_names)
        self.augmentation = dict(augmentation or {})
        self.augmentation_seed = int(augmentation_seed)
        self.epoch = 0
        selected = list(records)
        if max_samples is not None:
            selected = selected[: int(max_samples)]
        self.records = selected

    def __len__(self) -> int:
        """Return the number of image records."""
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        """Advance reproducible augmentation randomness between epochs."""
        self.epoch = int(epoch)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Load and return one image plus its detection targets."""
        record = self.records[index]
        image_path = self.resolve_image_path(record["image"])
        image, original_size = self.load_image(image_path)
        boxes = torch.tensor(record.get("boxes", []), dtype=torch.float32)
        if boxes.numel() == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
        else:
            boxes = boxes.reshape(-1, 4)
        labels = torch.tensor(record.get("labels", []), dtype=torch.long)
        scores = torch.tensor(record.get("scores", []), dtype=torch.float32)
        if scores.numel() == 0:
            scores = torch.zeros((0,), dtype=torch.float32)
        teacher_boxes = torch.tensor(
            record.get("teacher_boxes", []),
            dtype=torch.float32,
        ).reshape(-1, 4)
        all_boxes = torch.cat((boxes, teacher_boxes), dim=0)
        image, all_boxes = self._augment(image, all_boxes, index)
        boxes = all_boxes[: len(boxes)]
        teacher_boxes = all_boxes[len(boxes) :]
        return {
            "image": image.contiguous(),
            "target": {
                "boxes": boxes.contiguous(),
                "labels": labels.reshape(-1).contiguous(),
                "scores": scores.reshape(-1).contiguous(),
                "is_soft": bool(record.get("is_soft", False)),
                "image": str(image_path),
                "sample_id": record.get("sample_id", str(index)),
                "original_size": original_size,
                "teacher_boxes": teacher_boxes.contiguous(),
                "teacher_labels": torch.tensor(
                    record.get("teacher_labels", []),
                    dtype=torch.long,
                ).reshape(-1),
                "teacher_scores": torch.tensor(
                    record.get("teacher_scores", []),
                    dtype=torch.float32,
                ).reshape(-1),
            },
        }

    def resolve_image_path(self, image_value: str) -> Path:
        """Resolve one manifest image path."""
        image_path = Path(str(image_value)).expanduser()
        if image_path.is_absolute():
            return image_path
        return (self.dataset_root / image_path).resolve()

    def load_image(self, image_path: Path) -> tuple[torch.Tensor, tuple[int, int]]:
        """Read one image as a resized float tensor."""
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            original_size = image.size
            resized = image.resize(
                (self.input_size[1], self.input_size[0]),
                Image.Resampling.BILINEAR,
            )
            array = np.asarray(resized, dtype=np.float32).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous().div_(255.0)
        return tensor.contiguous(), original_size

    def _augment(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply reproducible in-memory transforms without touching source data."""
        if not self.augmentation:
            return image, boxes
        rng = random.Random(
            self.augmentation_seed + int(index) + self.epoch * 1_000_003
        )

        def probability(name: str) -> float:
            value = float(self.augmentation.get(name, 0.0))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"augmentation {name} must be in [0, 1]")
            return value

        if rng.random() < probability("horizontal_flip_probability"):
            image = torch.flip(image, dims=(2,))
            if boxes.numel():
                boxes = boxes[:, [2, 1, 0, 3]]
                boxes[:, [0, 2]] = 1.0 - boxes[:, [0, 2]]
        if rng.random() < probability("vertical_flip_probability"):
            image = torch.flip(image, dims=(1,))
            if boxes.numel():
                boxes = boxes[:, [0, 3, 2, 1]]
                boxes[:, [1, 3]] = 1.0 - boxes[:, [1, 3]]
        if rng.random() < probability("rotate90_probability"):
            turns = rng.choice((1, 2, 3)) if image.shape[1] == image.shape[2] else 2
            image = torch.rot90(image, k=turns, dims=(1, 2)).contiguous()
            boxes = _rotate_boxes_quarter_turns(boxes, turns)

        brightness = float(self.augmentation.get("brightness", 0.0))
        contrast = float(self.augmentation.get("contrast", 0.0))
        if brightness < 0.0 or contrast < 0.0:
            raise ValueError("augmentation brightness and contrast must be non-negative")
        if brightness:
            image = image * rng.uniform(1.0 - brightness, 1.0 + brightness)
        if contrast:
            mean = image.mean(dim=(1, 2), keepdim=True)
            image = mean + (image - mean) * rng.uniform(1.0 - contrast, 1.0 + contrast)
        return image.clamp_(0.0, 1.0).contiguous(), boxes.contiguous()


def detection_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-length detection targets."""
    images = torch.stack([item["image"].contiguous() for item in batch], dim=0)
    targets = []
    for item in batch:
        target = dict(item["target"])
        target["boxes"] = target["boxes"].reshape(-1, 4).contiguous()
        target["labels"] = target["labels"].reshape(-1).contiguous()
        target["scores"] = target["scores"].reshape(-1).contiguous()
        for key in ("teacher_boxes", "teacher_labels", "teacher_scores"):
            if key in target:
                shape = (-1, 4) if key == "teacher_boxes" else (-1,)
                target[key] = target[key].reshape(*shape).contiguous()
        targets.append(target)
    return {"images": images, "targets": targets}


def default_manifest_path(output_dir: str | Path, split: str) -> Path:
    """Return the default manifest path for a split."""
    return Path(output_dir) / "manifests" / f"vrsbench_{split}_detection.jsonl"
