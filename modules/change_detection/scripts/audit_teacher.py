"""Validate raw Change-Agent logits before allowing student distillation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import json
import sys

import numpy as np

from modules.change_detection.scripts.evaluate import divide, load_mask_records
from modules.change_detection.scripts.export_change_agent_logits import file_sha256
from modules.change_detection.scripts.train import load_teacher_logits_array


CLASS_NAMES = ("background", "road", "building")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit Change-Agent raw logits")
    parser.add_argument("--teacher-logits-jsonl", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--output")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = audit_teacher(
            Path(args.teacher_logits_jsonl),
            Path(args.references),
        )
        if args.output:
            output = Path(args.output).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=True, indent=2))
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


def audit_teacher(teacher_manifest: Path, references_manifest: Path) -> dict[str, Any]:
    """Require exact coverage and report binary quality of three-class logits."""
    teacher_manifest = teacher_manifest.expanduser().resolve()
    references_manifest = references_manifest.expanduser().resolve()
    rows = load_teacher_rows(teacher_manifest)
    references = load_mask_records(references_manifest)
    teacher_ids = set(rows)
    reference_ids = set(references)
    missing = sorted(reference_ids - teacher_ids)
    unexpected = sorted(teacher_ids - reference_ids)
    if missing or unexpected:
        raise ValueError(
            "teacher audit id mismatch: "
            f"missing={len(missing)} {missing[:5]}, "
            f"unexpected={len(unexpected)} {unexpected[:5]}"
        )
    class_pixels: Counter[int] = Counter()
    true_positive = false_positive = false_negative = true_negative = 0.0
    entropy_sum = 0.0
    pixel_count = 0
    checkpoint_hashes = set()
    for sample_id in sorted(reference_ids):
        row = rows[sample_id]
        checkpoint_hash = str(row.get("teacher_checkpoint_sha256", "")).strip()
        if not checkpoint_hash:
            raise ValueError(f"teacher row {sample_id} missing teacher checkpoint hash")
        checkpoint_hashes.add(checkpoint_hash)
        logits = load_teacher_logits_array(Path(row["teacher_logits"]), sample_id)
        reference = references[sample_id]
        if logits.shape[1:] != reference.shape:
            raise ValueError(
                f"teacher/reference shape mismatch for {sample_id}: "
                f"{logits.shape[1:]} vs {reference.shape}"
            )
        prediction = logits.argmax(axis=0)
        values, counts = np.unique(prediction, return_counts=True)
        class_pixels.update({int(value): int(count) for value, count in zip(values, counts)})
        prediction_change = prediction > 0
        reference_change = reference.astype(bool)
        true_positive += float(np.count_nonzero(prediction_change & reference_change))
        false_positive += float(np.count_nonzero(prediction_change & ~reference_change))
        false_negative += float(np.count_nonzero(~prediction_change & reference_change))
        true_negative += float(np.count_nonzero(~prediction_change & ~reference_change))
        shifted = logits - logits.max(axis=0, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum(axis=0, keepdims=True)
        entropy_sum += float(
            np.sum(-probabilities * np.log(np.clip(probabilities, 1e-12, None)))
        )
        pixel_count += int(reference.size)
    if len(checkpoint_hashes) != 1:
        raise ValueError("teacher manifest mixes multiple checkpoint identities")
    active_classes = sum(class_pixels[class_id] > 0 for class_id in range(3))
    if active_classes < 2:
        raise ValueError("teacher output is degenerate: fewer than two predicted classes")
    iou_change = divide(true_positive, true_positive + false_positive + false_negative)
    iou_background = divide(true_negative, true_negative + false_positive + false_negative)
    precision = divide(true_positive, true_positive + false_positive)
    recall = divide(true_positive, true_positive + false_negative)
    return {
        "action": "audit_teacher",
        "module": "change_detection",
        "status": "pass",
        "expected_samples": len(references),
        "teacher_samples": len(rows),
        "coverage": 1.0,
        "teacher_checkpoint_sha256": next(iter(checkpoint_hashes)),
        "teacher_class_pixels": {
            CLASS_NAMES[class_id]: class_pixels[class_id] for class_id in range(3)
        },
        "mean_entropy": round(entropy_sum / pixel_count, 6),
        "metrics": {
            "miou": round((iou_background + iou_change) / 2.0, 6),
            "iou_background": round(iou_background, 6),
            "iou_change": round(iou_change, 6),
            "precision_change": round(precision, 6),
            "recall_change": round(recall, 6),
            "f1_change": round(divide(2 * precision * recall, precision + recall), 6),
        },
    }


def load_teacher_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"teacher manifest not found: {path}")
    rows = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row.get("id", "")).strip()
        logits_value = row.get("teacher_logits")
        if not sample_id or not isinstance(logits_value, str) or not logits_value.strip():
            raise ValueError(f"teacher row {line_number} must include id and teacher_logits")
        if sample_id in rows:
            raise ValueError(f"duplicate teacher id: {sample_id}")
        if row.get("output_kind") != "raw_logits":
            raise ValueError(
                f"teacher row {sample_id} must declare output_kind=raw_logits"
            )
        logits_path = Path(logits_value).expanduser()
        if not logits_path.is_absolute():
            logits_path = path.parent / logits_path
        if not logits_path.is_file():
            raise FileNotFoundError(f"teacher logits file not found: {logits_path}")
        expected_sha256 = str(row.get("sha256", "")).strip().lower()
        if len(expected_sha256) != 64:
            raise ValueError(f"teacher row {sample_id} missing logits SHA256")
        actual_sha256 = file_sha256(logits_path)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"teacher logits SHA256 mismatch for {sample_id}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
        rows[sample_id] = {**row, "teacher_logits": str(logits_path.resolve())}
    if not rows:
        raise ValueError(f"empty teacher manifest: {path}")
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
