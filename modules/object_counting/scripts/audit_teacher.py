"""Audit an object-counting teacher manifest against fixed hard labels."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import argparse
import hashlib
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.object_counting.src.data import (
    index_records_by_image,
    load_manifest,
    validate_teacher_provenance,
)
from modules.object_counting.src.metrics import (
    CountingMetricAccumulator,
    detection_precision_recall,
    detection_recall_by_size,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit a counting teacher manifest")
    parser.add_argument("--hard-manifest", required=True)
    parser.add_argument("--teacher-manifest", required=True)
    parser.add_argument("--output-json")
    parser.add_argument("--student-metrics-json")
    parser.add_argument("--teacher-metadata-json")
    parser.add_argument("--confidence-threshold", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def audit_teacher_records(
    hard_records: Sequence[Dict[str, Any]],
    teacher_records: Sequence[Dict[str, Any]],
    *,
    confidence_threshold: float,
    iou_threshold: float,
    student_metrics: Optional[Dict[str, Any]] = None,
    teacher_resources: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute fixed-GT teacher quality and coverage metrics."""
    provenance = validate_teacher_provenance(teacher_records)
    teacher_by_image = index_records_by_image(
        teacher_records,
        context="teacher audit manifest",
    )
    accumulator = CountingMetricAccumulator()
    size_totals = {
        name: {"matched": 0, "targets": 0}
        for name in ("small", "medium", "large")
    }
    matched_images = 0
    for hard in hard_records:
        image_key = str(hard["image"]).replace("\\", "/")
        teacher = teacher_by_image.get(image_key, {})
        matched_images += int(bool(teacher))
        hard_by_class: Dict[int, list[list[float]]] = {}
        teacher_by_class: Dict[int, list[Dict[str, Any]]] = {}
        for box, label in zip(hard.get("boxes", []), hard.get("labels", [])):
            hard_by_class.setdefault(int(label), []).append(box)
        for box, label, score in zip(
            teacher.get("boxes", []),
            teacher.get("labels", []),
            teacher.get("scores", []),
        ):
            if float(score) < float(confidence_threshold):
                continue
            teacher_by_class.setdefault(int(label), []).append({
                "bbox": box,
                "confidence": float(score),
            })
        for class_index in sorted(set(hard_by_class) | set(teacher_by_class)):
            predictions = teacher_by_class.get(class_index, [])
            targets = hard_by_class.get(class_index, [])
            tp, fp, fn = detection_precision_recall(
                predictions,
                targets,
                iou_threshold=float(iou_threshold),
            )
            size_result = detection_recall_by_size(
                predictions,
                targets,
                iou_threshold=float(iou_threshold),
            )
            for bucket, values in size_result.items():
                size_totals[bucket]["matched"] += values["matched"]
                size_totals[bucket]["targets"] += values["targets"]
            accumulator.update(
                class_name=str(class_index),
                predicted_count=len(predictions),
                target_count=len(targets),
                true_positive=tp,
                false_positive=fp,
                false_negative=fn,
            )
    metrics = accumulator.compute()
    metrics["per_size"] = {
        bucket: {
            **values,
            "recall": values["matched"] / values["targets"] if values["targets"] else 0.0,
        }
        for bucket, values in size_totals.items()
    }
    comparable_student = student_metrics or {}
    teacher_key = (
        float(metrics.get("accuracy", 0.0)),
        -float(metrics.get("mae", float("inf"))),
        -float(metrics.get("rmse", float("inf"))),
    )
    student_key = (
        float(comparable_student.get("accuracy", 0.0)),
        -float(comparable_student.get("mae", float("inf"))),
        -float(comparable_student.get("rmse", float("inf"))),
    )
    resource_identity_matches = bool(teacher_resources) and all(
        str(teacher_resources.get(key, "")) == str(provenance.get(key, ""))
        for key in ("teacher_name", "teacher_version", "checkpoint_sha256")
    )
    has_resource_evidence = resource_identity_matches and all(
        key in teacher_resources
        for key in ("inference_seconds", "images", "peak_cuda_memory_mb")
    )
    gate_passed = bool(comparable_student) and has_resource_evidence and teacher_key > student_key
    return {
        "provenance": provenance,
        "resources": teacher_resources or {},
        "hard_images": len(hard_records),
        "teacher_manifest_images": len(teacher_records),
        "teacher_images_matched": matched_images,
        "image_coverage": matched_images / len(hard_records) if hard_records else 0.0,
        "confidence_threshold": float(confidence_threshold),
        "iou_threshold": float(iou_threshold),
        "metrics": metrics,
        "student_metrics": comparable_student,
        "gate": {
            "passed": gate_passed,
            "teacher_better_than_student": bool(comparable_student) and teacher_key > student_key,
            "resource_evidence_complete": has_resource_evidence,
            "resource_identity_matches": resource_identity_matches,
            "selection_order": ["accuracy", "mae", "rmse"],
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        plan = {
            "module": "object_counting",
            "action": "audit_teacher",
            "hard_manifest": str(Path(args.hard_manifest).expanduser()),
            "teacher_manifest": str(Path(args.teacher_manifest).expanduser()),
            "confidence_threshold": args.confidence_threshold,
            "iou_threshold": args.iou_threshold,
            "output_json": args.output_json,
            "student_metrics_json": args.student_metrics_json,
            "teacher_metadata_json": args.teacher_metadata_json,
            "dry_run": bool(args.dry_run),
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0
        hard_manifest = Path(args.hard_manifest).expanduser()
        teacher_manifest = Path(args.teacher_manifest).expanduser()
        hard_manifest_sha256 = _sha256(hard_manifest)
        teacher_manifest_sha256 = _sha256(teacher_manifest)
        student_payload = (
            json.loads(Path(args.student_metrics_json).read_text(encoding="utf-8"))
            if args.student_metrics_json
            else None
        )
        student_metrics = (
            student_payload.get("metrics", student_payload)
            if isinstance(student_payload, dict)
            else None
        )
        if not isinstance(student_payload, dict) or (
            student_payload.get("manifest_sha256") != hard_manifest_sha256
        ):
            raise ValueError(
                "student metrics must be evaluated on the same hard manifest"
            )
        teacher_resources = (
            json.loads(Path(args.teacher_metadata_json).read_text(encoding="utf-8"))
            if args.teacher_metadata_json
            else None
        )
        result = audit_teacher_records(
            load_manifest(hard_manifest),
            load_manifest(teacher_manifest),
            confidence_threshold=args.confidence_threshold,
            iou_threshold=args.iou_threshold,
            student_metrics=student_metrics,
            teacher_resources=teacher_resources,
        )
        result["hard_manifest_sha256"] = hard_manifest_sha256
        result["teacher_manifest_sha256"] = teacher_manifest_sha256
        if args.output_json:
            output = Path(args.output_json).expanduser()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"[object_counting audit_teacher] {error}", file=sys.stderr)
        return 2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
