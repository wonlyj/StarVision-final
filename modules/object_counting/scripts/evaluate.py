"""Evaluation entry point for the object-counting module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import argparse
import hashlib
import json
import logging
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.object_counting.src.data import load_manifest, summarize_manifest
from modules.object_counting.src.metrics import calibrate_count_thresholds
from modules.object_counting.src.training import (
    build_dataloader,
    ensure_vrsbench_manifests,
    evaluate_detector,
    load_model_for_evaluation,
    resolve_path,
)


MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "eval.yaml"
BASE_CONFIG = MODULE_ROOT / "configs" / "default.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build the module evaluation parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate StarVision object counting"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dataset", default="VRSBench")
    parser.add_argument("--split", default="val")
    parser.add_argument("--manifest")
    parser.add_argument("--checkpoint")
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--object-type")
    parser.add_argument("--negative-classes-per-image", type=int, default=0)
    parser.add_argument("--rebuild-manifests", action="store_true")
    parser.add_argument("--output-json")
    parser.add_argument("--calibrate-thresholds", action="store_true")
    parser.add_argument(
        "--threshold-candidates",
        default="0.1,0.2,0.3,0.4,0.5,0.6,0.7",
    )
    parser.add_argument("--min-calibration-samples", type=int, default=20)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--device")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _load_yaml(path_value: str | Path) -> Dict[str, Any]:
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("Evaluation config root must be an object")
    return data


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_checkpoint_path(path_value: str | Path) -> Path:
    """Resolve checkpoints with the same convention as ObjectCountingModule."""
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    if path.parts and path.parts[0] == "modules":
        return (PROJECT_ROOT / path).resolve()
    if path.parts and path.parts[0] == "weights":
        return (MODULE_ROOT / path).resolve()
    return (PROJECT_ROOT / path).resolve()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run dry-run validation or evaluate a trained detector checkpoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        base_config = _load_yaml(BASE_CONFIG)
        eval_config = _load_yaml(args.config)
        config = _deep_update(base_config, eval_config)

        if args.calibrate_thresholds and not args.manifest:
            raise ValueError("--calibrate-thresholds requires a fixed --manifest")

        if args.dataset != "VRSBench":
            raise ValueError("object_counting evaluation currently supports VRSBench")
        if args.split not in {"train", "val"}:
            raise ValueError("--split must be 'train' or 'val'")

        data_config = config.get("data", {})
        output_dir = (
            args.output_dir
            or config.get("evaluation", {}).get("output_dir")
            or config.get("training", {}).get(
                "output_dir",
                "modules/object_counting/outputs",
            )
        )
        checkpoint = (
            args.checkpoint
            or config.get("checkpoint")
            or "modules/object_counting/weights/object_detector.pth"
        )
        plan = {
            "module": "object_counting",
            "action": "evaluate",
            "config": str(Path(args.config).resolve()),
            "dataset": args.dataset,
            "split": args.split,
            "manifest": args.manifest,
            "checkpoint": checkpoint,
            "data_root": args.data_root
            or data_config.get("vrsbench_path", "datasets/VRSBench"),
            "output_dir": output_dir,
            "batch_size": args.batch_size or config.get("batch_size", 1),
            "num_workers": (
                args.num_workers
                if args.num_workers is not None
                else config.get("num_workers", 4)
            ),
            "max_samples": args.max_samples,
            "object_type": args.object_type,
            "negative_classes_per_image": args.negative_classes_per_image,
            "metrics": config.get("metrics", ["accuracy", "mae", "rmse"]),
            "dry_run": bool(args.dry_run),
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0

        class_names = tuple(config.get("class_names", []))
        if not class_names:
            raise ValueError("class_names must be configured for evaluation")
        if args.manifest:
            evaluation_manifest = Path(args.manifest).expanduser()
            records = load_manifest(args.manifest)
            if args.calibrate_thresholds and any(
                str(record.get("split", "")).lower() == "val" for record in records
            ):
                raise ValueError(
                    "threshold calibration refuses manifests marked as official val"
                )
        else:
            manifests = ensure_vrsbench_manifests(
                dataset_root=plan["data_root"],
                output_dir=plan["output_dir"],
                class_names=class_names,
                rebuild=bool(args.rebuild_manifests),
            )
            records = load_manifest(manifests[args.split])
            evaluation_manifest = Path(manifests[args.split])
        data_loader = build_dataloader(
            records,
            dataset_root=plan["data_root"],
            input_size=config.get("input_size", [640, 640]),
            class_names=class_names,
            batch_size=int(plan["batch_size"]),
            num_workers=int(plan["num_workers"]),
            shuffle=False,
            max_samples=args.max_samples,
        )
        resolved_checkpoint = _resolve_checkpoint_path(checkpoint)
        if not resolved_checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {resolved_checkpoint}")

        device = args.device or config.get("device", "cuda:0")
        precision = args.precision or config.get("precision", "fp16")
        model = load_model_for_evaluation(
            checkpoint=resolved_checkpoint,
            class_names=class_names,
            width=int(config.get("model_width", 24)),
            device=device,
            precision=precision,
        )
        threshold_candidates = [
            float(value.strip())
            for value in args.threshold_candidates.split(",")
            if value.strip()
        ]
        calibration_samples = [] if args.calibrate_thresholds else None
        metrics = evaluate_detector(
            model=model,
            data_loader=data_loader,
            class_names=model.class_names,
            min_confidence=float(config.get("min_confidence", 0.3)),
            nms_iou_threshold=float(config.get("nms_iou_threshold", 0.5)),
            max_detections=int(config.get("max_detections", 300)),
            device=next(model.parameters()).device,
            precision=precision,
            object_type=args.object_type,
            calibration_samples=calibration_samples,
            calibration_floor=(
                min(threshold_candidates) if args.calibrate_thresholds else None
            ),
            negative_classes_per_image=args.negative_classes_per_image,
        )
        expected_images = len(data_loader.dataset)
        evaluated_images = int(metrics.get("evaluated_images", -1))
        if evaluated_images != expected_images:
            raise RuntimeError(
                "evaluation image coverage mismatch: "
                f"expected {expected_images}, evaluated {evaluated_images}"
            )
        selected_records = records[:expected_images]
        manifest_audit = summarize_manifest(selected_records)
        result = {
            "module": "object_counting",
            "dataset": args.dataset,
            "split": args.split,
            "checkpoint": str(resolved_checkpoint),
            "metrics": metrics,
            "data_audit": {
                **manifest_audit,
                "evaluated_images": evaluated_images,
                "image_coverage": evaluated_images / manifest_audit["manifest_rows"],
                "query_samples": int(metrics.get("samples", 0)),
            },
            "evaluation_manifest": str(evaluation_manifest),
            "manifest_sha256": _sha256(evaluation_manifest),
        }
        if calibration_samples is not None:
            result["threshold_calibration"] = calibrate_count_thresholds(
                calibration_samples,
                candidates=threshold_candidates,
                shared_threshold=float(config.get("min_confidence", 0.3)),
                min_samples_per_class=args.min_calibration_samples,
            )
        if args.output_json:
            output_json = resolve_path(args.output_json)
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        yaml.YAMLError,
        ImportError,
    ) as error:
        print(f"[object_counting evaluate] {error}", file=sys.stderr)
    return 2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
