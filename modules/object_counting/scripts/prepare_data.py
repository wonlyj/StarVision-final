"""Prepare object-counting detection manifests and optional teacher labels."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import argparse
import hashlib
import json
import sys
import time

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.object_counting.src.data import (
    convert_vrsbench_split,
    default_manifest_path,
    load_manifest,
    summarize_manifest,
    write_manifest,
)
from modules.object_counting.src.model import DEFAULT_CLASS_NAMES
from modules.object_counting.src.training import resolve_path
from modules.object_counting.src.utils import normalize_object_type


MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "default.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build the data preparation parser."""
    parser = argparse.ArgumentParser(
        description="Prepare VRSBench detection data for object counting"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--split", choices=["train", "val", "all"], default="all")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument(
        "--teacher-backend",
        choices=["none", "ultralytics_obb", "external_manifest"],
        default="none",
    )
    parser.add_argument("--teacher-checkpoint")
    parser.add_argument("--teacher-source-manifest")
    parser.add_argument("--teacher-output")
    parser.add_argument("--teacher-confidence", type=float, default=0.25)
    parser.add_argument("--teacher-name", default="YOLOv8-OBB")
    parser.add_argument("--teacher-version", default="unknown")
    parser.add_argument("--teacher-license", default="unknown")
    parser.add_argument("--teacher-resource-metadata")
    parser.add_argument("--teacher-class-map")
    parser.add_argument("--integrity-manifest")
    parser.add_argument("--audit-output")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _load_yaml(path_value: str) -> Dict[str, Any]:
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("Config root must be an object")
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Prepare manifests and optional teacher pseudo labels."""
    parser = build_parser()
    args = parser.parse_args(argv)
    payload: Dict[str, Any] = {
        "module": "object_counting",
        "manifests": [],
        "teacher": None,
    }
    try:
        config = _load_yaml(args.config)
        data_root = args.data_root or config.get("data", {}).get(
            "vrsbench_path",
            "datasets/VRSBench",
        )
        output_dir = args.output_dir or config.get("training", {}).get(
            "output_dir",
            "modules/object_counting/outputs",
        )
        class_names = tuple(config.get("class_names", DEFAULT_CLASS_NAMES))
        splits = ["train", "val"] if args.split == "all" else [args.split]
        plan = {
            "module": "object_counting",
            "action": "prepare_data",
            "data_root": data_root,
            "output_dir": output_dir,
            "splits": splits,
            "teacher_backend": args.teacher_backend,
            "teacher_checkpoint": args.teacher_checkpoint,
            "dry_run": bool(args.dry_run),
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0

        output_root = resolve_path(output_dir)
        results = payload["manifests"]
        for split in splits:
            manifest_path = default_manifest_path(output_root, split)
            if args.rebuild or not manifest_path.is_file():
                result = convert_vrsbench_split(
                    data_root,
                    split,
                    manifest_path,
                    class_names=class_names,
                    max_images=args.max_images,
                )
            else:
                result = {
                    "split": split,
                    "manifest": str(manifest_path),
                    "status": "exists",
                }
            result["manifest_audit"] = summarize_manifest(
                load_manifest(manifest_path)
            )
            results.append(result)

        teacher_result = None
        if args.teacher_backend != "none":
            if args.teacher_backend == "ultralytics_obb":
                source_manifest = args.teacher_source_manifest or str(
                    default_manifest_path(output_root, "train")
                )
                teacher_output = args.teacher_output or str(
                    output_root / "teacher_pseudo_labels" / "train_ultralytics_obb.jsonl"
                )
                teacher_result = generate_ultralytics_teacher_manifest(
                    data_root=data_root,
                    source_manifest=source_manifest,
                    output_manifest=teacher_output,
                    teacher_checkpoint=args.teacher_checkpoint,
                    class_names=class_names,
                    confidence_threshold=float(args.teacher_confidence),
                    teacher_name=args.teacher_name,
                    teacher_version=args.teacher_version,
                    teacher_license=args.teacher_license,
                )
            elif args.teacher_backend == "external_manifest":
                if not args.teacher_source_manifest or not args.teacher_output:
                    raise ValueError(
                        "external_manifest requires --teacher-source-manifest "
                        "and --teacher-output"
                    )
                teacher_result = import_external_teacher_manifest(
                    source_manifest=args.teacher_source_manifest,
                    output_manifest=args.teacher_output,
                    teacher_checkpoint=args.teacher_checkpoint,
                    teacher_name=args.teacher_name,
                    teacher_version=args.teacher_version,
                    teacher_license=args.teacher_license,
                    teacher_resource_metadata=args.teacher_resource_metadata,
                    teacher_class_map=args.teacher_class_map,
                    class_names=class_names,
                )
        payload["teacher"] = teacher_result
        if args.integrity_manifest:
            validate_preparation_contract(payload, args.integrity_manifest)
            payload["integrity_validation"] = {
                "status": "pass",
                "manifest": str(Path(args.integrity_manifest).expanduser()),
            }
        if args.audit_output:
            write_preparation_audit(payload, args.audit_output)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, yaml.YAMLError) as error:
        payload["integrity_validation"] = {
            "status": "fail",
            "error": str(error),
        }
        if args.audit_output:
            try:
                write_preparation_audit(payload, args.audit_output)
            except OSError as audit_error:
                print(
                    f"[object_counting prepare_data] audit write failed: {audit_error}",
                    file=sys.stderr,
                )
        print(f"[object_counting prepare_data] {error}", file=sys.stderr)
        return 2


def write_preparation_audit(
    payload: Dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Write machine-readable preparation evidence on success or failure."""
    audit_path = resolve_path(output_path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return audit_path


def validate_preparation_contract(
    payload: Dict[str, Any],
    manifest_path: str | Path,
) -> None:
    """Validate prepared manifests against the controlled data contract."""
    manifest = Path(manifest_path).expanduser()
    contract = json.loads(manifest.read_text(encoding="utf-8"))[
        "data_integrity_policy"
    ]
    by_split = {
        str(result["split"]): result
        for result in payload.get("manifests", [])
    }
    expected_annotations = contract["expected_source_annotations"]
    expected_rows = contract["expected_prepared_manifest_rows"]
    for split in sorted(expected_annotations):
        if split not in by_split:
            raise ValueError(f"integrity contract requires prepared split: {split}")
        result = by_split[split]
        actual_annotations = int(result.get("stats", {}).get("annotation_files", -1))
        if actual_annotations != int(expected_annotations[split]):
            raise ValueError(
                f"{split} source annotation count mismatch: "
                f"expected {expected_annotations[split]}, got {actual_annotations}"
            )
        actual_rows = int(result["manifest_audit"]["manifest_rows"])
        if actual_rows != int(expected_rows[split]):
            raise ValueError(
                f"{split} prepared manifest row mismatch: "
                f"expected {expected_rows[split]}, got {actual_rows}"
            )

    actual_groups = by_split["train"].get("duplicate_image_groups", [])
    expected_groups = contract["approved_matching_duplicate_groups"]
    if actual_groups != expected_groups:
        raise ValueError(
            "prepared duplicate image groups differ from the approved contract"
        )


def generate_ultralytics_teacher_manifest(
    *,
    data_root: str | Path,
    source_manifest: str | Path,
    output_manifest: str | Path,
    teacher_checkpoint: Optional[str],
    class_names: Sequence[str],
    confidence_threshold: float,
    teacher_name: str = "YOLOv8-OBB",
    teacher_version: str = "unknown",
    teacher_license: str = "unknown",
) -> Dict[str, Any]:
    """
    Generate teacher pseudo labels with an optional Ultralytics OBB detector.

    The function imports Ultralytics only when explicitly requested so normal
    project tests and supervised training do not depend on that package.
    """
    if not teacher_checkpoint:
        raise ValueError("--teacher-checkpoint is required for ultralytics_obb")
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise ImportError(
            "Ultralytics is required only for --teacher-backend ultralytics_obb"
        ) from error

    dataset_root = resolve_path(data_root)
    records = load_manifest(source_manifest)
    output_path = resolve_path(output_manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    class_lookup = [normalize_object_type(name) for name in class_names]
    checkpoint_path = resolve_path(teacher_checkpoint)
    teacher = YOLO(str(checkpoint_path))
    checkpoint_sha256 = _sha256(checkpoint_path)
    provenance = {
        "teacher_name": str(teacher_name),
        "teacher_version": str(teacher_version),
        "teacher_license": str(teacher_license),
        "checkpoint_sha256": checkpoint_sha256,
        "backend": "ultralytics_obb",
        "confidence_threshold": float(confidence_threshold),
    }

    written = 0
    boxes_written = 0
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        torch = None
    inference_started = time.perf_counter()
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            image_path = dataset_root / record["image"]
            result = teacher.predict(
                source=str(image_path),
                conf=confidence_threshold,
                verbose=False,
            )[0]
            image_height, image_width = result.orig_shape[:2]
            detections = _extract_ultralytics_boxes(
                result,
                image_width=image_width,
                image_height=image_height,
                teacher_names=getattr(teacher, "names", {}),
                class_lookup=class_lookup,
            )
            pseudo = {
                "sample_id": f"teacher/{record.get('sample_id', image_path.stem)}",
                "dataset": record.get("dataset", "VRSBench"),
                "split": record.get("split", "train"),
                "image": record["image"],
                "boxes": [item["box"] for item in detections],
                "labels": [item["label"] for item in detections],
                "scores": [item["score"] for item in detections],
                "object_classes": [class_names[item["label"]] for item in detections],
                "is_soft": True,
                "source": "ultralytics_obb_teacher",
                "teacher": provenance,
            }
            handle.write(json.dumps(pseudo, ensure_ascii=False) + "\n")
            written += 1
            boxes_written += len(detections)
    inference_seconds = time.perf_counter() - inference_started
    peak_cuda_memory_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch is not None and torch.cuda.is_available()
        else 0.0
    )
    metadata = {
        **provenance,
        "inference_seconds": float(inference_seconds),
        "images": int(written),
        "milliseconds_per_image": (
            inference_seconds * 1000.0 / written if written else 0.0
        ),
        "peak_cuda_memory_mb": float(peak_cuda_memory_mb),
    }
    metadata_path = output_path.with_suffix(output_path.suffix + ".metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "backend": "ultralytics_obb",
        "source_manifest": str(source_manifest),
        "output_manifest": str(output_path),
        "records": written,
        "boxes": boxes_written,
        "metadata": str(metadata_path),
        "provenance": provenance,
        "resources": metadata,
    }


def import_external_teacher_manifest(
    *,
    source_manifest: str | Path,
    output_manifest: str | Path,
    teacher_checkpoint: Optional[str],
    teacher_name: str,
    teacher_version: str,
    teacher_license: str,
    teacher_resource_metadata: Optional[str] = None,
    teacher_class_map: Optional[str] = None,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
) -> Dict[str, Any]:
    """Normalize an external open-source teacher into the project schema."""
    if not teacher_checkpoint:
        raise ValueError("--teacher-checkpoint is required for provenance")
    values = (teacher_name, teacher_version, teacher_license)
    if any(not str(value).strip() or str(value).strip().lower() == "unknown" for value in values):
        raise ValueError("teacher name, version, and license must be explicit")
    checkpoint = resolve_path(teacher_checkpoint)
    if not teacher_class_map:
        raise ValueError("external_manifest requires --teacher-class-map")
    raw_mapping = json.loads(
        Path(teacher_class_map).expanduser().read_text(encoding="utf-8")
    )
    if not isinstance(raw_mapping, dict) or not raw_mapping:
        raise ValueError("teacher class map must be a non-empty JSON object")
    normalized_names = [normalize_object_type(name) for name in class_names]
    class_mapping: Dict[str, int] = {}
    for source_label, target in raw_mapping.items():
        if isinstance(target, int):
            target_index = int(target)
            if not 0 <= target_index < len(class_names):
                raise ValueError(f"mapped class index out of range: {target_index}")
        else:
            normalized_target = normalize_object_type(str(target))
            if normalized_target not in normalized_names:
                raise ValueError(f"mapped class name is unsupported: {target}")
            target_index = normalized_names.index(normalized_target)
        class_mapping[str(source_label)] = target_index
    provenance = {
        "teacher_name": str(teacher_name),
        "teacher_version": str(teacher_version),
        "teacher_license": str(teacher_license),
        "checkpoint_sha256": _sha256(checkpoint),
        "backend": "external_manifest",
        "class_mapping": class_mapping,
    }
    records = load_manifest(source_manifest)
    normalized = []
    for record in records:
        item = dict(record)
        mapped_labels = []
        for label in item.get("labels", []):
            key = str(int(label))
            if key not in class_mapping:
                raise ValueError(f"teacher class id {key} is missing from class map")
            mapped_labels.append(class_mapping[key])
        item["labels"] = mapped_labels
        item["is_soft"] = True
        item["source"] = "external_teacher_manifest"
        item["teacher"] = provenance
        normalized.append(item)
    if not teacher_resource_metadata:
        raise ValueError("external_manifest requires --teacher-resource-metadata")
    resources = json.loads(
        Path(teacher_resource_metadata).expanduser().read_text(encoding="utf-8")
    )
    required_resources = ("inference_seconds", "images", "peak_cuda_memory_mb")
    if not isinstance(resources, dict) or any(key not in resources for key in required_resources):
        raise ValueError(
            "teacher resource metadata must contain inference_seconds, images, "
            "and peak_cuda_memory_mb"
        )
    output = write_manifest(normalized, resolve_path(output_manifest))
    metadata_path = output.with_suffix(output.suffix + ".metadata.json")
    metadata_path.write_text(
        json.dumps({**provenance, **resources}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "backend": "external_manifest",
        "source_manifest": str(source_manifest),
        "output_manifest": str(output),
        "records": len(normalized),
        "boxes": sum(len(record.get("boxes", [])) for record in normalized),
        "provenance": provenance,
        "metadata": str(metadata_path),
    }


def _sha256(path: Path) -> str:
    """Return a streaming SHA256 digest for teacher provenance."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_ultralytics_boxes(
    result: Any,
    *,
    image_width: int,
    image_height: int,
    teacher_names: Any,
    class_lookup: Sequence[str],
) -> list[Dict[str, Any]]:
    """Extract normalized HBB pseudo boxes from an Ultralytics result."""
    boxes_object = getattr(result, "obb", None)
    if boxes_object is None or len(boxes_object) == 0:
        boxes_object = getattr(result, "boxes", None)
    if boxes_object is None or len(boxes_object) == 0:
        return []

    xyxy = getattr(boxes_object, "xyxy", None)
    cls = getattr(boxes_object, "cls", None)
    conf = getattr(boxes_object, "conf", None)
    if xyxy is None or cls is None or conf is None:
        return []

    detections: list[Dict[str, Any]] = []
    for box_tensor, class_tensor, score_tensor in zip(xyxy.cpu(), cls.cpu(), conf.cpu()):
        teacher_label = int(class_tensor.item())
        teacher_name = _teacher_name(teacher_names, teacher_label)
        normalized_name = normalize_object_type(teacher_name)
        if normalized_name not in class_lookup:
            continue
        label = class_lookup.index(normalized_name)
        x1, y1, x2, y2 = [float(value) for value in box_tensor.tolist()]
        box = [
            max(0.0, min(1.0, x1 / max(1, image_width))),
            max(0.0, min(1.0, y1 / max(1, image_height))),
            max(0.0, min(1.0, x2 / max(1, image_width))),
            max(0.0, min(1.0, y2 / max(1, image_height))),
        ]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        detections.append({
            "box": box,
            "label": label,
            "score": float(score_tensor.item()),
        })
    return detections


def _teacher_name(teacher_names: Any, label: int) -> str:
    """Resolve one teacher class id to a class name."""
    if isinstance(teacher_names, dict):
        return str(teacher_names.get(label, label))
    if isinstance(teacher_names, Sequence) and not isinstance(teacher_names, (str, bytes)):
        if 0 <= label < len(teacher_names):
            return str(teacher_names[label])
    return str(label)


if __name__ == "__main__":
    raise SystemExit(main())
