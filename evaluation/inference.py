"""Production-module inference runner for evaluation manifests."""

from __future__ import annotations

import base64
import importlib
import json
from pathlib import Path
import time
from typing import Any

from evaluation.io import write_jsonl
from evaluation.resources import ResourceSampler, environment_snapshot, latency_summary


MODULES = {
    "change_detection": ("modules.change_detection.src.module", "ChangeDetectionModule"),
    "change_captioning": ("modules.change_captioning.src.module", "ChangeCaptioningModule"),
    "image_captioning": ("modules.image_captioning.src.module", "ImageCaptioningModule"),
    "visual_grounding": ("modules.visual_grounding.src.module", "VisualGroundingModule"),
    "visual_qa": ("modules.visual_qa.src.module", "VisualQAModule"),
    "object_counting": ("modules.object_counting.src.module", "ObjectCountingModule"),
    "scene_classification": ("modules.scene_classification.src.module", "SceneClassificationModule"),
    "semantic_segmentation": ("modules.semantic_segmentation.src.module", "SemanticSegmentationModule"),
}


def default_config(task: str, project_root: Path, device: str, precision: str) -> dict[str, Any]:
    config: dict[str, Any] = {"device": device, "precision": precision, "mock_mode": False}
    shared_mllm = {
        "model_path": str((project_root / "models/Qwen2-VL-2B-Instruct").resolve()),
        "device": device,
        "precision": precision,
        "fallback_precisions": [precision],
        "local_files_only": True,
    }
    adapters = {
        "change_captioning": "modules/change_captioning/weights/lora_adapter",
        "image_captioning": "modules/image_captioning/weights/lora_adapter",
        "visual_qa": "modules/visual_qa/weights/lora_adapter",
    }
    if task in adapters:
        config.update({
            "adapter_name": task,
            "adapter_path": str((project_root / adapters[task]).resolve()),
            "shared_mllm": dict(shared_mllm),
        })
    if task == "visual_grounding":
        visual_shared_mllm = dict(shared_mllm)
        visual_shared_mllm["trust_remote_code"] = True
        config.update({
            "checkpoint": "modules/visual_grounding/weights/grounding_head.pth",
            "visual_feature_dim": 1024,
            "vision_encoder": {
                "type": "shared_mllm",
                "feature_dim": 1024,
                "projection": "adaptive_avg_pool",
                "shared_mllm": visual_shared_mllm,
            },
        })
    return config


def load_module(task: str, config: dict[str, Any]) -> Any:
    module_name, class_name = MODULES[task]
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(config)


def _save_mask(
    task: str,
    sample_id: str,
    result: dict[str, Any],
    output_path: Path,
    project_root: Path,
) -> str:
    if task == "change_detection":
        encoded = result["change_mask_data"]["mask_base64"]
    else:
        encoded = result["mask_png_base64"]
    relative = Path("artifacts") / "predicted_masks" / f"{sample_id}.png"
    destination = output_path.parent / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(base64.b64decode(encoded))
    try:
        return destination.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(destination.resolve())


def _prediction(
    task: str,
    sample_id: str,
    result: dict[str, Any],
    output_path: Path,
    project_root: Path,
) -> dict[str, Any]:
    row: dict[str, Any] = {"id": sample_id, "status": result.get("status", "error")}
    if row["status"] == "error":
        row.update({"error": result.get("error"), "error_type": result.get("error_type")})
        return row
    fields = {
        "change_captioning": ("caption",),
        "image_captioning": ("caption",),
        "visual_grounding": ("bbox", "bbox_type"),
        "visual_qa": ("answer", "question_type", "refusal"),
        "object_counting": ("count",),
        "scene_classification": ("label", "label_index"),
    }
    if task in {"change_detection", "semantic_segmentation"}:
        row["mask"] = _save_mask(task, sample_id, result, output_path, project_root)
        row["label_map_id"] = (
            "binary-change-v1"
            if task == "change_detection"
            else result.get("label_map_id", "isprs-potsdam-6class-v1")
        )
    else:
        for field in fields[task]:
            if field in result:
                row[field] = result[field]
    row["module_inference_time_ms"] = result.get("inference_time_ms")
    return row


def _resolve_inputs(inputs: dict[str, Any], project_root: Path) -> dict[str, Any]:
    resolved = dict(inputs)
    for key in ("image", "image_t1", "image_t2"):
        value = resolved.get(key)
        if not isinstance(value, str):
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = project_root / path
        resolved[key] = str(path.resolve())
    return resolved


def generate_predictions(
    task: str,
    manifest_rows: list[dict[str, Any]],
    output_path: str | Path,
    *,
    project_root: str | Path,
    device: str,
    precision: str,
    config_override: dict[str, Any] | None = None,
    warmup: int = 1,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    destination = Path(output_path).resolve()
    config = default_config(task, root, device, precision)
    if config_override:
        for key, value in config_override.items():
            if key == "shared_mllm" and isinstance(value, dict):
                config.setdefault("shared_mllm", {}).update(value)
            else:
                config[key] = value
    generated: list[dict[str, Any]] = []
    latencies: list[float] = []
    warmup_latencies: list[float] = []
    with ResourceSampler(device_index=int(str(device).split(":")[-1]) if "cuda" in device else 0) as sampler:
        startup = time.perf_counter()
        module = load_module(task, config)
        lightweight_init_ms = (time.perf_counter() - startup) * 1000
        for row in manifest_rows[:max(0, warmup)]:
            warmup_started = time.perf_counter()
            module(_resolve_inputs(dict(row["inputs"]), root))
            warmup_latencies.append((time.perf_counter() - warmup_started) * 1000)
        for row in manifest_rows:
            started = time.perf_counter()
            result = module(_resolve_inputs(dict(row["inputs"]), root))
            elapsed_ms = (time.perf_counter() - started) * 1000
            prediction = _prediction(task, str(row["id"]), result, destination, root)
            prediction["wall_time_ms"] = round(elapsed_ms, 4)
            generated.append(prediction)
            latencies.append(elapsed_ms)
    write_jsonl(destination, generated)
    return {
        "predictions": str(destination),
        "lightweight_module_initialization_ms": round(lightweight_init_ms, 4),
        "warmup_latency_including_lazy_load": latency_summary(warmup_latencies),
        "cold_start_note": "For lazy MLLM modules, the first warmup sample includes base-model loading; use benchmark_mllm.py for TTFT.",
        "warmup_samples": min(max(0, warmup), len(manifest_rows)),
        "batch_size": 1,
        "latency": latency_summary(latencies),
        "resources": sampler.summary(),
        "environment": environment_snapshot(),
        "config": json.loads(json.dumps(config, default=str)),
    }
