"""Fail-fast checks before a Linux 4090 full evaluation."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import sys


DATASETS = ("LEVIR-MCI", "VRSBench", "POTSDAM", "NWPU-RESISC45", "MME-Real-RS", "XLRS-Bench")
ARTIFACTS = (
    "modules/change_detection/weights/change_detector.pth",
    "modules/change_captioning/weights/lora_adapter/adapter_config.json",
    "modules/image_captioning/weights/lora_adapter/adapter_config.json",
    "modules/visual_qa/weights/lora_adapter/adapter_config.json",
    "modules/visual_grounding/weights/grounding_head.pth",
    "modules/object_counting/weights/object_detector.pth",
    "modules/scene_classification/weights/eo_encoder.pth",
    "modules/scene_classification/weights/scene_classifier.pth",
    "modules/semantic_segmentation/weights/eo_encoder.pth",
    "modules/semantic_segmentation/weights/segmenter_head.pth",
    "models/Qwen2-VL-2B-Instruct/config.json",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--allow-incomplete-xlrs", action="store_true")
    parser.add_argument("--xlrs-complete", action="store_true", help="Explicitly confirm the complete XLRS-Bench copy is installed")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    checks: list[dict[str, object]] = []
    for name in DATASETS:
        path = root / "datasets" / name
        checks.append({"kind": "dataset", "name": name, "ok": path.is_dir(), "path": str(path)})
    checks.append({
        "kind": "dataset_identity",
        "name": "XLRS-Bench completeness assertion",
        "ok": bool(args.xlrs_complete),
        "detail": "This flag is an operator assertion; formal results still require 16-subtask claim metadata and full coverage.",
    })
    for relative in ARTIFACTS:
        path = root / relative
        checks.append({"kind": "artifact", "name": relative, "ok": path.exists(), "path": str(path)})
    for module in ("torch", "transformers", "fastapi", "cv2", "pycocoevalcap", "psutil", "pynvml"):
        try:
            importlib.import_module(module)
            ok, detail = True, None
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        checks.append({"kind": "dependency", "name": module, "ok": ok, "detail": detail})
    import torch
    checks.append({"kind": "runtime", "name": "cuda_available", "ok": torch.cuda.is_available(), "detail": torch.version.cuda})
    checks.append({"kind": "system", "name": "java_for_meteor", "ok": shutil.which("java") is not None})
    requirement_files = []
    for directory, names, filenames in os.walk(root, topdown=True, followlinks=False):
        if Path(directory) == root:
            names[:] = [name for name in names if name != "datasets"]
        requirement_files.extend(
            Path(directory) / name
            for name in filenames
            if name.startswith("requirements") and name.endswith(".txt")
        )
    requirement_files.sort()
    checks.append({"kind": "package", "name": "single_requirements", "ok": requirement_files == [root / "requirements.txt"], "detail": [str(path) for path in requirement_files]})
    failed = [check for check in checks if not check["ok"]]
    if args.allow_incomplete_xlrs:
        failed = [
            check for check in failed
            if not (
                (check["kind"] == "dataset" and check["name"] == "XLRS-Bench")
                or check["name"] == "XLRS-Bench completeness assertion"
            )
        ]
    payload = {"root": str(root), "python": sys.version, "checks": checks, "failed_count": len(failed)}
    print(json.dumps(payload, ensure_ascii=True, indent=2))
    return 2 if args.strict and failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
