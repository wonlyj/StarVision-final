"""Head-only training loops for the frozen Qwen visual-token baseline."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Sequence
import json
import random

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from modules.semantic_segmentation.src.data import rgb_mask_to_index
from modules.semantic_segmentation.src.metrics import SegmentationConfusionMatrix
from modules.semantic_segmentation.src.training import source_tile_ownership
from shared.qwen_eo_heads import QwenSceneTokenHead, QwenSegmentationTokenHead
from shared.vision_encoder import SharedVisionEncoder


def _cache_key(row: Mapping[str, Any]) -> str:
    return str(row.get("id") or row.get("image") or "")


def _cache_path(cache_root: str | Path, row: Mapping[str, Any]) -> Path:
    key = _cache_key(row)
    if not key:
        raise ValueError("Qwen feature-cache row has no stable id or image path")
    return Path(cache_root).expanduser().resolve() / "features" / f"{sha256(key.encode('utf-8')).hexdigest()}.pt"


def export_qwen_feature_cache(
    encoder: SharedVisionEncoder,
    records: Sequence[Mapping[str, Any]],
    data_root: str | Path,
    cache_root: str | Path,
    *,
    model_identity: str,
    pool_scene_tokens: bool = False,
) -> dict[str, Any]:
    """Export frozen Qwen visual tokens once for repeatable head training."""
    root = Path(data_root).expanduser().resolve()
    target = Path(cache_root).expanduser().resolve()
    feature_dir = target / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    index_rows: list[dict[str, Any]] = []
    feature_dim: int | None = None
    for row in records:
        encoded = encoder.encode(str(root / str(row["image"])))
        features = encoded.get("features")
        grid_size = encoded.get("grid_size")
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            raise ValueError("Qwen visual encoder returned invalid cached features")
        if not isinstance(grid_size, (list, tuple)) or len(grid_size) != 2:
            raise ValueError("Qwen visual encoder returned invalid cached grid_size")
        if pool_scene_tokens:
            features = features.mean(dim=0, keepdim=True)
            grid_size = (1, 1)
        if feature_dim is None:
            feature_dim = int(features.shape[-1])
        elif feature_dim != int(features.shape[-1]):
            raise ValueError("Qwen feature width changed within one cache")
        cache_file = _cache_path(target, row)
        cached_features = features.detach().to(
            device="cpu", dtype=torch.float16
        ).contiguous()
        features_sha256 = sha256(cached_features.numpy().tobytes()).hexdigest()
        payload = {
            "format_version": 1,
            "record_key": _cache_key(row),
            "image": str(row["image"]),
            "image_sha256": row.get("image_sha256"),
            "model_identity": str(model_identity),
            "features": cached_features,
            "features_sha256": features_sha256,
            "grid_size": [int(grid_size[0]), int(grid_size[1])],
        }
        torch.save(payload, cache_file)
        index_rows.append({
            "record_key": payload["record_key"],
            "image": payload["image"],
            "image_sha256": payload["image_sha256"],
            "cache_file": cache_file.relative_to(target).as_posix(),
            "tokens": int(features.shape[0]),
            "feature_dim": int(features.shape[1]),
            "grid_size": payload["grid_size"],
            "features_sha256": features_sha256,
        })
    index_rows.sort(key=lambda item: item["record_key"])
    index_path = target / "index.jsonl"
    index_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in index_rows),
        encoding="utf-8",
    )
    identity = {
        "format_version": 1,
        "model_identity": str(model_identity),
        "pool_scene_tokens": bool(pool_scene_tokens),
        "records": len(index_rows),
        "feature_dim": feature_dim,
        "index_sha256": sha256(index_path.read_bytes()).hexdigest(),
    }
    (target / "cache_identity.json").write_text(
        json.dumps(identity, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return identity


def load_cached_qwen_feature(
    cache_root: str | Path,
    row: Mapping[str, Any],
) -> dict[str, Any]:
    """Load and semantically validate one local feature-cache record."""
    path = _cache_path(cache_root, row)
    if not path.is_file():
        raise FileNotFoundError(f"Qwen cached feature not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping) or payload.get("format_version") != 1:
        raise ValueError(f"Unsupported Qwen feature cache record: {path}")
    if payload.get("record_key") != _cache_key(row):
        raise ValueError(f"Qwen feature cache record identity mismatch: {path}")
    expected_hash = row.get("image_sha256")
    if expected_hash and payload.get("image_sha256") != expected_hash:
        raise ValueError(f"Qwen feature cache image identity mismatch: {path}")
    features = payload.get("features")
    if not isinstance(features, torch.Tensor) or features.ndim != 2:
        raise ValueError(f"Invalid Qwen cached tensor: {path}")
    actual_feature_hash = sha256(
        features.cpu().contiguous().numpy().tobytes()
    ).hexdigest()
    if payload.get("features_sha256") != actual_feature_hash:
        raise ValueError(f"Qwen cached tensor checksum mismatch: {path}")
    return dict(payload)


def infer_cached_qwen_feature_dim(
    cache_root: str | Path,
    row: Mapping[str, Any],
) -> int:
    """Return the width of one validated cached feature tensor."""
    return int(load_cached_qwen_feature(cache_root, row)["features"].shape[-1])


def build_qwen_vision_encoder(
    model_path: str | Path,
    *,
    device: str,
    precision: str,
    output_dim: int | None = 1024,
) -> SharedVisionEncoder:
    """Build a frozen, offline Qwen visual encoder using the shared runtime."""
    return SharedVisionEncoder({
        "type": "shared_mllm",
        "output_dim": output_dim,
        "projection": "adaptive_avg_pool",
        "shared_mllm": {
            "model_path": str(Path(model_path).expanduser().resolve()),
            "device": device,
            "precision": precision,
            "fallback_precisions": ["fp16"],
            "local_files_only": True,
            "max_loaded_adapters": 1,
        },
    })


def infer_qwen_feature_dim(
    encoder: SharedVisionEncoder,
    image_path: str | Path,
) -> int:
    """Encode one audited sample and return the effective token width."""
    encoded = encoder.encode(str(image_path))
    features = encoded.get("features")
    if not isinstance(features, torch.Tensor) or features.ndim != 2:
        raise ValueError("Qwen visual encoder returned invalid sample features")
    return int(features.shape[-1])


def run_qwen_scene_epoch(
    head: QwenSceneTokenHead,
    encoder: SharedVisionEncoder | None,
    records: Sequence[Mapping[str, Any]],
    data_root: str | Path,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    seed: int = 42,
    feature_cache_root: str | Path | None = None,
) -> dict[str, float]:
    """Train or evaluate a scene head while keeping Qwen fully frozen."""
    ordered = list(records)
    training = optimizer is not None
    head.train(training)
    if training:
        random.Random(seed).shuffle(ordered)
    total_loss = 0.0
    correct = 0
    top5 = 0
    confusion: torch.Tensor | None = None
    root = Path(data_root).expanduser().resolve()
    for row in ordered:
        if feature_cache_root:
            encoded = load_cached_qwen_feature(feature_cache_root, row)
        elif encoder is not None:
            encoded = encoder.encode(str(root / str(row["image"])))
        else:
            raise ValueError("Qwen scene training needs an encoder or feature cache")
        logits = head(encoded["features"])
        target = torch.tensor([int(row["class_index"])], device=device)
        loss = F.cross_entropy(logits.float(), target)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite Qwen scene-head loss")
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.detach().cpu())
        predictions = logits.topk(min(5, logits.shape[1]), dim=1).indices
        predicted = int(predictions[0, 0].item())
        correct += int(predicted == target.item())
        top5 += int(bool((predictions[0] == target.item()).any()))
        if confusion is None:
            confusion = torch.zeros(
                (logits.shape[1], logits.shape[1]), dtype=torch.int64
            )
        confusion[target.item(), predicted] += 1
    count = max(len(ordered), 1)
    if confusion is None:
        raise ValueError("Qwen scene records are empty")
    true_positive = confusion.diag().float()
    precision = true_positive / confusion.sum(dim=0).float().clamp_min(1)
    recall_denominator = confusion.sum(dim=1).float()
    recall = true_positive / recall_denominator.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    valid = recall_denominator > 0
    return {
        "loss": total_loss / count,
        "accuracy": correct / count,
        "top5_accuracy": top5 / count,
        "macro_f1": float(f1[valid].mean()) if bool(valid.any()) else 0.0,
        "confusion_matrix": confusion.tolist(),
        "samples": len(ordered),
    }


def evaluate_qwen_source_tiles(
    head: QwenSegmentationTokenHead,
    encoder: SharedVisionEncoder | None,
    records: Sequence[Mapping[str, Any]],
    processed_root: str | Path,
    prepared_root: str | Path,
    *,
    device: torch.device,
    feature_cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Reconstruct source tiles and evaluate the frozen-Qwen segmentation route."""
    by_tile: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        by_tile.setdefault(str(row["source_tile"]), []).append(dict(row))
    if not by_tile:
        raise ValueError("Qwen source-tile evaluation requires non-empty records")
    processed = Path(processed_root).expanduser().resolve()
    prepared = Path(prepared_root).expanduser().resolve()
    overall = SegmentationConfusionMatrix(num_classes=head.num_classes)
    per_tile: dict[str, dict[str, Any]] = {}
    head.eval()
    for tile_id, tile_rows in sorted(by_tile.items()):
        source_width = int(tile_rows[0]["source_width"])
        source_height = int(tile_rows[0]["source_height"])
        patch_size = int(tile_rows[0]["patch_size"])
        windows: dict[tuple[int, int, int, int], dict[str, Any]] = {}
        for row in sorted(tile_rows, key=lambda item: int(item["patch_index"])):
            window = row["window"]
            key = tuple(int(window[name]) for name in ("x0", "y0", "x1", "y1"))
            windows.setdefault(key, row)
        x_ownership = source_tile_ownership(
            [window[0] for window in windows],
            patch_size=patch_size, source_length=source_width,
        )
        y_ownership = source_tile_ownership(
            [window[1] for window in windows],
            patch_size=patch_size, source_length=source_height,
        )
        prediction_tile = torch.full((source_height, source_width), 255, dtype=torch.uint8)
        target_tile = torch.full_like(prediction_tile, 255)
        coverage = torch.zeros_like(prediction_tile, dtype=torch.bool)
        for window, row in windows.items():
            mask_root = prepared if row["mask_source"] == "repaired_overlay" else processed
            with Image.open(mask_root / str(row["mask"])) as source:
                target = torch.from_numpy(
                    rgb_mask_to_index(np.asarray(source.convert("RGB"))).astype(np.uint8)
                )
            if feature_cache_root:
                encoded = load_cached_qwen_feature(feature_cache_root, row)
            elif encoder is not None:
                encoded = encoder.encode(str(processed / str(row["image"])))
            else:
                raise ValueError("Qwen source-tile evaluation needs an encoder or cache")
            with torch.inference_mode():
                prediction = head(
                    encoded["features"], tuple(encoded["grid_size"]), tuple(target.shape),
                ).argmax(dim=1)[0].to(torch.uint8).cpu()
            x0, y0, _, _ = window
            gx0, gx1, lx0, lx1 = x_ownership[x0]
            gy0, gy1, ly0, ly1 = y_ownership[y0]
            prediction_tile[gy0:gy1, gx0:gx1] = prediction[ly0:ly1, lx0:lx1]
            target_tile[gy0:gy1, gx0:gx1] = target[ly0:ly1, lx0:lx1]
            coverage[gy0:gy1, gx0:gx1] = True
        if not bool(coverage.all()):
            raise RuntimeError(f"Qwen source tile has uncovered pixels: {tile_id}")
        tile_confusion = SegmentationConfusionMatrix(num_classes=head.num_classes)
        tile_confusion.update(prediction_tile, target_tile)
        overall.update(prediction_tile, target_tile)
        per_tile[tile_id] = {
            **tile_confusion.compute(),
            "unique_windows": len(windows),
            "manifest_rows": len(tile_rows),
        }
    return {
        **overall.compute(),
        "evaluated_source_tiles": len(by_tile),
        "per_source_tile": per_tile,
        "evaluation_unit": "reconstructed_source_tile",
    }


def run_qwen_segmentation_epoch(
    head: QwenSegmentationTokenHead,
    encoder: SharedVisionEncoder | None,
    records: Sequence[Mapping[str, Any]],
    processed_root: str | Path,
    prepared_root: str | Path,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    seed: int = 42,
    feature_cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Train or evaluate the coarse Qwen-token decoder on full LOGCAN patches."""
    ordered = list(records)
    training = optimizer is not None
    head.train(training)
    if training:
        random.Random(seed).shuffle(ordered)
    processed = Path(processed_root).expanduser().resolve()
    prepared = Path(prepared_root).expanduser().resolve()
    confusion = torch.zeros((head.num_classes, head.num_classes), dtype=torch.int64)
    total_loss = 0.0
    for row in ordered:
        image_path = processed / str(row["image"])
        mask_root = prepared if row["mask_source"] == "repaired_overlay" else processed
        with Image.open(mask_root / str(row["mask"])) as source:
            target_array = rgb_mask_to_index(np.asarray(source.convert("RGB")))
        target = torch.from_numpy(target_array.astype(np.int64)).to(device)
        if feature_cache_root:
            encoded = load_cached_qwen_feature(feature_cache_root, row)
        elif encoder is not None:
            encoded = encoder.encode(str(image_path))
        else:
            raise ValueError("Qwen segmentation training needs an encoder or feature cache")
        logits = head(
            encoded["features"],
            tuple(encoded["grid_size"]),
            tuple(target.shape),
        )
        loss = F.cross_entropy(logits.float(), target.unsqueeze(0))
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite Qwen segmentation-head loss")
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.detach().cpu())
        prediction = logits.detach().argmax(dim=1)[0].cpu()
        truth = target.detach().cpu()
        encoded_pairs = truth * head.num_classes + prediction
        confusion += torch.bincount(
            encoded_pairs.reshape(-1),
            minlength=head.num_classes ** 2,
        ).reshape(head.num_classes, head.num_classes)
    intersection = confusion.diag().float()
    union = confusion.sum(dim=0) + confusion.sum(dim=1) - intersection
    valid = union > 0
    per_class = torch.where(valid, intersection / union.clamp_min(1), torch.nan)
    count = max(len(ordered), 1)
    return {
        "loss": total_loss / count,
        "miou": float(torch.nanmean(per_class)) if bool(valid.any()) else 0.0,
        "pixel_accuracy": float(intersection.sum() / confusion.sum().clamp_min(1)),
        "per_class_iou": [None if torch.isnan(value) else float(value) for value in per_class],
    }


__all__ = (
    "build_qwen_vision_encoder",
    "export_qwen_feature_cache",
    "evaluate_qwen_source_tiles",
    "infer_cached_qwen_feature_dim",
    "infer_qwen_feature_dim",
    "load_cached_qwen_feature",
    "run_qwen_scene_epoch",
    "run_qwen_segmentation_epoch",
)
