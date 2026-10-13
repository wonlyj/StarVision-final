"""Evaluate a scene-classification checkpoint on a fixed manifest."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence
import argparse
import json
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.scene_classification.src.data import load_manifest
from modules.scene_classification.src.model import load_scene_head
from modules.scene_classification.src.training import build_loader, run_scene_epoch
from shared.eo_encoder import get_shared_eo_encoder
from shared.qwen_eo_heads import load_qwen_head_checkpoint
from shared.qwen_eo_training import build_qwen_vision_encoder, run_qwen_scene_epoch


def build_parser() -> argparse.ArgumentParser:
    """Build the scene-classification evaluation parser."""
    parser = argparse.ArgumentParser(description="Evaluate StarVision scene classification")
    parser.add_argument("--config")
    parser.add_argument("--dataset", default="NWPU-RESISC45")
    parser.add_argument("--backend", choices=["shared_eo", "qwen_tokens"], default="shared_eo")
    parser.add_argument("--data-root", default="datasets/NWPU-RESISC45")
    parser.add_argument("--manifest", default="datasets/manifests/scene_classification/val.jsonl")
    parser.add_argument(
        "--encoder-checkpoint",
        default="modules/scene_classification/weights/eo_encoder.pth",
    )
    parser.add_argument("--checkpoint", default="modules/scene_classification/weights/scene_classifier.pth")
    parser.add_argument("--qwen-model-path")
    parser.add_argument("--qwen-feature-cache")
    parser.add_argument("--qwen-feature-dim", type=int, default=1024)
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Evaluate a fixed manifest or print a dry-run plan."""
    args = build_parser().parse_args(argv)
    if args.dataset not in {"all", "NWPU-RESISC45"}:
        print("[scene_classification evaluate] dataset must be NWPU-RESISC45 or all")
        return 2
    plan = vars(args).copy()
    plan.update({"module": "scene_classification", "action": "evaluate"})
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    try:
        device = torch.device(args.device)
        dtype = torch.float32 if device.type == "cpu" or args.precision == "fp32" else (torch.float16 if args.precision == "fp16" else torch.bfloat16)
        rows = load_manifest(args.manifest)
        if args.backend == "qwen_tokens":
            model, metadata = load_qwen_head_checkpoint(args.checkpoint, task="scene")
            model.to(device=device).eval()
            encoder = None
            if not args.qwen_feature_cache:
                if not args.qwen_model_path:
                    raise ValueError(
                        "Route A evaluation needs --qwen-model-path or --qwen-feature-cache"
                    )
                encoder = build_qwen_vision_encoder(
                    args.qwen_model_path, device=str(device),
                    precision=args.precision, output_dim=args.qwen_feature_dim,
                )
            metrics = run_qwen_scene_epoch(
                model, encoder, rows, args.data_root, device=device,
                feature_cache_root=args.qwen_feature_cache,
            )
        else:
            encoder, _ = get_shared_eo_encoder(args.encoder_checkpoint, device=str(device), dtype=dtype)
            model, metadata = load_scene_head(args.checkpoint, encoder, args.encoder_checkpoint)
            model.to(device=device, dtype=dtype).eval()
            loader = build_loader(rows, args.data_root, input_size=(args.input_size, args.input_size), batch_size=args.batch_size, num_workers=args.num_workers, augment=False, shuffle=False)
            metrics = run_scene_epoch(model, loader, device=device, precision=args.precision)
        result = {"module": "scene_classification", "dataset": "NWPU-RESISC45", "manifest": str(Path(args.manifest).resolve()), "label_map_id": metadata.get("label_map_id"), "metrics": metrics}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"[scene_classification evaluate] {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
