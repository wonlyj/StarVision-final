"""Compatibility entry point plus binary training-audit helpers.

Formal competition scoring is owned by :mod:`evaluation`; the helpers below
remain only for teacher/training diagnostics and do not import historical code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from evaluation.run_task import main


def divide(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0.0 else numerator / denominator


def load_mask_records(path: Path) -> dict[str, np.ndarray]:
    manifest = path.expanduser().resolve()
    records: dict[str, np.ndarray] = {}
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row.get("id", "")).strip()
        mask_value = row.get("mask") or row.get("mask_path") or row.get("change_mask")
        if not sample_id or not isinstance(mask_value, str):
            raise ValueError(f"mask row {line_number} must include id and mask path")
        if sample_id in records:
            raise ValueError(f"duplicate id in {manifest}: {sample_id}")
        mask_path = Path(mask_value).expanduser()
        if not mask_path.is_absolute():
            mask_path = manifest.parent / mask_path
        with Image.open(mask_path) as image:
            records[sample_id] = np.asarray(image.convert("L"), dtype=np.uint8) > 0
    if not records:
        raise ValueError(f"no mask records found in {manifest}")
    return records


def evaluate_mask_files(predictions_path: Path, references_path: Path) -> dict[str, Any]:
    predictions = load_mask_records(predictions_path)
    references = load_mask_records(references_path)
    missing = sorted(set(references) - set(predictions))
    unexpected = sorted(set(predictions) - set(references))
    if missing or unexpected:
        raise ValueError(
            f"mask id mismatch: missing={len(missing)}, unexpected={len(unexpected)}"
        )
    tp = fp = fn = tn = 0
    for sample_id in sorted(references):
        prediction = predictions[sample_id]
        reference = references[sample_id]
        if prediction.shape != reference.shape:
            raise ValueError("mask shape mismatch")
        tp += int(np.count_nonzero(prediction & reference))
        fp += int(np.count_nonzero(prediction & ~reference))
        fn += int(np.count_nonzero(~prediction & reference))
        tn += int(np.count_nonzero(~prediction & ~reference))
    iou_background = divide(tn, tn + fp + fn)
    iou_change = divide(tp, tp + fp + fn)
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    metrics = {
        "miou": (iou_background + iou_change) / 2,
        "iou_background": iou_background,
        "iou_change": iou_change,
        "precision_change": precision,
        "recall_change": recall,
        "f1_change": divide(2 * precision * recall, precision + recall),
    }
    return {
        "action": "evaluate_training_diagnostic",
        "module": "change_detection",
        "expected_samples": len(references),
        "prediction_samples": len(predictions),
        "evaluated_samples": len(references),
        "valid_pixels": tp + fp + fn + tn,
        "coverage": 1.0,
        "metrics": {key: round(value, 6) for key, value in metrics.items()},
    }


if __name__ == "__main__":
    raise SystemExit(main(default_task="change_detection"))
