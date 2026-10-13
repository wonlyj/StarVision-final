"""Deprecated mask-to-pseudo-logits exporter kept for CLI compatibility."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import json
import shlex
import subprocess
import sys

import numpy as np

from modules.change_detection.scripts.train import load_jsonl, print_json


def build_parser() -> argparse.ArgumentParser:
    """Build the teacher-logits export parser."""
    parser = argparse.ArgumentParser(
        description="Run an external teacher and export TinyCD distillation logits"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--teacher-command", required=True)
    parser.add_argument("--teacher-checkpoint")
    parser.add_argument("--output-jsonl", default="outputs/change_detection/teacher_logits.jsonl")
    parser.add_argument("--logits-dir", default="outputs/change_detection/teacher_logits")
    parser.add_argument("--mask-dir", default="outputs/change_detection/teacher_masks")
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--logit-margin", type=float, default=5.0)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--keep-masks", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run teacher inference and write teacher-logits JSONL."""
    parser = build_parser()
    args = parser.parse_args(argv)
    plan = {
        "action": "export_teacher_logits",
        "module": "change_detection",
        "train_jsonl": args.train_jsonl,
        "teacher_command": args.teacher_command,
        "teacher_checkpoint": args.teacher_checkpoint,
        "output_jsonl": args.output_jsonl,
        "logits_dir": args.logits_dir,
        "mask_dir": args.mask_dir,
        "num_classes": args.num_classes,
        "logit_margin": args.logit_margin,
        "requires": [
            "prepared change_detection train JSONL",
            "external MCI/Change-Agent teacher command available on AutoDL",
            "teacher checkpoint kept outside Git",
        ],
    }
    if args.dry_run:
        plan["status"] = "disabled"
        plan["replacement"] = (
            "modules/change_detection/scripts/export_change_agent_logits.py"
        )
        print_json(plan)
        return 0
    print(
        "mask-to-logits pseudo-label export is disabled; use "
        "export_change_agent_logits.py to export raw pre-softmax teacher logits",
        file=sys.stderr,
    )
    return 2


def export_teacher_logits(args: argparse.Namespace) -> dict[str, Any]:
    """Export teacher logits from an external mask-producing teacher."""
    train_jsonl = Path(args.train_jsonl).expanduser().resolve()
    output_jsonl = Path(args.output_jsonl).expanduser().resolve()
    logits_dir = Path(args.logits_dir).expanduser().resolve()
    mask_dir = Path(args.mask_dir).expanduser().resolve()
    if args.num_classes < 2:
        raise ValueError("--num-classes must be at least 2")
    if args.logit_margin <= 0:
        raise ValueError("--logit-margin must be positive")

    records = load_jsonl(train_jsonl)
    if args.max_samples > 0:
        records = records[:args.max_samples]
    logits_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    exported_rows: list[dict[str, str]] = []
    for index, record in enumerate(records):
        sample_id = safe_sample_id(record, index)
        mask_output = mask_dir / f"{sample_id}.png"
        logits_output = logits_dir / f"{sample_id}.npy"
        command = render_teacher_command(
            args.teacher_command,
            record,
            mask_output,
            args.teacher_checkpoint,
        )
        subprocess.run(command, check=True)
        mask = load_teacher_mask(mask_output)
        logits = mask_to_logits(
            mask,
            num_classes=args.num_classes,
            logit_margin=args.logit_margin,
        )
        np.save(logits_output, logits)
        exported_rows.append({
            "id": str(record["id"]),
            "teacher_logits": str(logits_output),
        })
        if not args.keep_masks:
            mask_output.unlink(missing_ok=True)

    with output_jsonl.open("w", encoding="utf-8", newline="\n") as handle:
        for row in exported_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "action": "export_teacher_logits",
        "module": "change_detection",
        "exported_samples": len(exported_rows),
        "output_jsonl": str(output_jsonl),
        "logits_dir": str(logits_dir),
        "mask_dir": str(mask_dir),
    }


def safe_sample_id(record: dict[str, Any], index: int) -> str:
    """Return a filesystem-safe sample id."""
    raw_id = str(record.get("id") or f"sample_{index:06d}")
    safe = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in raw_id)
    return safe or f"sample_{index:06d}"


def render_teacher_command(
    template: str,
    record: dict[str, Any],
    mask_output: Path,
    teacher_checkpoint: str | None,
) -> list[str]:
    """Render a shell-free teacher command from placeholders."""
    values = {
        "id": str(record.get("id", "")),
        "image_t1": str(record["image_t1"]),
        "image_t2": str(record["image_t2"]),
        "mask": str(record.get("mask", "")),
        "mask_output": str(mask_output),
        "teacher_checkpoint": teacher_checkpoint or "",
    }
    return [
        part.format(**values)
        for part in shlex.split(template, posix=False)
    ]


def load_teacher_mask(mask_path: Path) -> np.ndarray:
    """Load a teacher mask as integer class ids."""
    from PIL import Image

    if not mask_path.is_file():
        raise FileNotFoundError(f"teacher did not create mask output: {mask_path}")
    with Image.open(mask_path) as image:
        array = np.asarray(image.convert("L"), dtype=np.uint8)
    if array.max(initial=0) >= 255:
        array = (array > 0).astype(np.uint8)
    return array.astype(np.int64)


def mask_to_logits(
    mask: np.ndarray,
    *,
    num_classes: int,
    logit_margin: float,
) -> np.ndarray:
    """Convert a teacher class mask into pseudo logits for KL distillation."""
    class_mask = np.asarray(mask, dtype=np.int64)
    class_mask = np.clip(class_mask, 0, num_classes - 1)
    logits = np.full(
        (num_classes, class_mask.shape[0], class_mask.shape[1]),
        -float(logit_margin),
        dtype=np.float32,
    )
    for class_id in range(num_classes):
        logits[class_id][class_mask == class_id] = float(logit_margin)
    return logits


if __name__ == "__main__":
    raise SystemExit(main())
