"""Generate strict binary mask predictions from a TinyCD-Lite checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import hashlib
import json
import sys

import numpy as np

from modules.change_detection.scripts.export_change_agent_logits import (
    atomic_write_jsonl,
    file_sha256,
)
from modules.change_detection.scripts.train import load_jsonl, parse_input_size, resolve_device
from modules.change_detection.src.model import TinyCDLite
from modules.change_detection.src.utils import load_rgb_image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict binary change masks")
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--masks-dir", required=True)
    parser.add_argument("--input-size", default="256,256")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    plan = {
        "action": "predict",
        "module": "change_detection",
        "input_jsonl": args.input_jsonl,
        "checkpoint": args.checkpoint,
        "output_jsonl": args.output_jsonl,
        "masks_dir": args.masks_dir,
        "input_size": args.input_size,
        "device": args.device,
        "confidence_threshold": args.confidence_threshold,
    }
    if args.dry_run:
        print_json(plan)
        return 0
    try:
        if not 0.0 <= args.confidence_threshold <= 1.0:
            raise ValueError("--confidence-threshold must be between 0 and 1")
        result = predict_manifest(
            Path(args.input_jsonl).expanduser().resolve(),
            Path(args.checkpoint).expanduser().resolve(),
            Path(args.output_jsonl).expanduser().resolve(),
            Path(args.masks_dir).expanduser().resolve(),
            parse_input_size(args.input_size),
            args.device,
            args.confidence_threshold,
        )
        print_json({**plan, **result})
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


def predict_manifest(
    input_jsonl: Path,
    checkpoint: Path,
    output_jsonl: Path,
    masks_dir: Path,
    size: tuple[int, int],
    device_value: str,
    confidence_threshold: float,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as functional
    from PIL import Image

    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    records = load_jsonl(input_jsonl)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError("checkpoint must contain state_dict and metadata")
    meta = payload.get("meta") or {}
    if meta.get("num_classes") != 2:
        raise ValueError(
            "checkpoint is not a binary round-two model; expected meta.num_classes=2"
        )
    device = resolve_device(device_value)
    model = TinyCDLite(num_classes=2)
    model.load_state_dict(payload["state_dict"])
    model.eval().to(device)
    masks_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.inference_mode():
        for record in records:
            sample_id = record["id"]
            image_t1 = load_rgb_image(record["image_t1"], "image_t1", size)
            image_t2 = load_rgb_image(record["image_t2"], "image_t2", size)
            tensor_t1 = torch.from_numpy(
                np.ascontiguousarray(image_t1.transpose(2, 0, 1)[None, ...])
            ).to(device)
            tensor_t2 = torch.from_numpy(
                np.ascontiguousarray(image_t2.transpose(2, 0, 1)[None, ...])
            ).to(device)
            logits = model(tensor_t1, tensor_t2)
            probability_change = functional.softmax(logits, dim=1)[:, 1]
            mask = (probability_change >= confidence_threshold).to(torch.uint8)
            values = mask[0].cpu().numpy()
            safe_id = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:16]
            mask_path = masks_dir / f"{safe_id}.png"
            temporary = mask_path.with_name(f".{mask_path.name}.tmp")
            Image.fromarray(values, mode="L").save(temporary, format="PNG")
            temporary.replace(mask_path)
            rows.append({
                "id": sample_id,
                "mask": str(mask_path.resolve()),
                "mask_sha256": file_sha256(mask_path),
            })
    atomic_write_jsonl(output_jsonl, rows)
    return {
        "predicted_samples": len(rows),
        "checkpoint_sha256": file_sha256(checkpoint),
        "coverage": 1.0,
    }


def print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
