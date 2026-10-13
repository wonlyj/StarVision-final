"""Training and evaluation utilities for the Grounding Head."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional
import json
import logging
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from modules.visual_grounding.src.metrics import (
    StratifiedGroundingMetricAccumulator,
    aligned_generalized_box_iou,
    aligned_box_iou,
)
from modules.visual_grounding.src.model import (
    GroundingHead,
    bbox_cxcywh_from_raw,
    bbox_from_raw,
)


logger = logging.getLogger(__name__)


class GroundingLoss(nn.Module):
    """Multi-task localization loss for HBB baseline training."""

    def __init__(
        self,
        *,
        bbox_weight: float = 5.0,
        giou_weight: float = 2.0,
        iou_weight: float = 1.0,
        uniqueness_weight: float = 0.5,
        center_weight: float = 0.0,
        region_weight: float = 0.0,
        ranking_weight: float = 0.0,
        auxiliary_bbox_weight: float = 0.0,
        small_object_weight: float = 0.0,
        small_object_area_threshold: float = 0.01,
        ranking_margin: float = 0.5,
    ) -> None:
        super().__init__()
        self.bbox_weight = float(bbox_weight)
        self.giou_weight = float(giou_weight)
        self.iou_weight = float(iou_weight)
        self.uniqueness_weight = float(uniqueness_weight)
        self.center_weight = float(center_weight)
        self.region_weight = float(region_weight)
        self.ranking_weight = float(ranking_weight)
        self.auxiliary_bbox_weight = float(auxiliary_bbox_weight)
        self.small_object_weight = float(small_object_weight)
        self.small_object_area_threshold = float(small_object_area_threshold)
        self.ranking_margin = float(ranking_margin)
        if self.small_object_area_threshold <= 0:
            raise ValueError("small_object_area_threshold must be positive")

    def forward(
        self,
        outputs: Mapping[str, torch.Tensor],
        target_bbox: torch.Tensor,
        target_unique: torch.Tensor,
        *,
        visual_mask: Optional[torch.Tensor] = None,
        grid_sizes: Optional[list[tuple[int, int]]] = None,
    ) -> Dict[str, torch.Tensor]:
        predicted_bbox = bbox_from_raw(outputs["bbox_raw"])
        sample_weights = self._sample_weights(target_bbox)
        target_cxcywh = _xyxy_to_cxcywh(target_bbox)
        bbox_per_sample = F.smooth_l1_loss(
            bbox_cxcywh_from_raw(outputs["bbox_raw"]),
            target_cxcywh,
            reduction="none",
        ).mean(dim=-1)
        bbox_loss = _weighted_mean(bbox_per_sample, sample_weights)
        giou_per_sample = 1.0 - aligned_generalized_box_iou(
            predicted_bbox,
            target_bbox,
        )
        giou_loss = _weighted_mean(giou_per_sample, sample_weights)
        center_loss = _weighted_mean(
            _normalized_center_distance(predicted_bbox, target_bbox),
            sample_weights,
        )
        target_iou = aligned_box_iou(
            predicted_bbox.detach(),
            target_bbox,
        )
        iou_loss = _weighted_mean(F.binary_cross_entropy_with_logits(
            outputs["iou_logit"],
            target_iou,
            reduction="none",
        ), sample_weights)
        uniqueness_loss = F.binary_cross_entropy_with_logits(
            outputs["uniqueness_logit"],
            target_unique,
        )
        region_loss = predicted_bbox.new_zeros(())
        ranking_loss = predicted_bbox.new_zeros(())
        if "attention_logits" in outputs:
            if visual_mask is None or grid_sizes is None:
                raise ValueError(
                    "visual_mask and grid_sizes are required for spatial loss"
                )
            region_targets = _build_region_targets(
                target_bbox,
                visual_mask,
                grid_sizes,
            )
            valid = visual_mask.to(dtype=predicted_bbox.dtype)
            token_loss = F.binary_cross_entropy_with_logits(
                outputs["attention_logits"],
                region_targets,
                reduction="none",
            )
            region_per_sample = (
                token_loss * valid
            ).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
            region_loss = _weighted_mean(region_per_sample, sample_weights)
            ranking_per_sample = _hard_negative_ranking_loss(
                outputs["attention_logits"],
                region_targets.bool(),
                visual_mask,
                margin=self.ranking_margin,
            )
            ranking_loss = _weighted_mean(
                ranking_per_sample,
                sample_weights,
            )

        auxiliary_loss = predicted_bbox.new_zeros(())
        stages = outputs.get("bbox_stages_raw")
        if stages is not None and stages.shape[1] > 1:
            stage_losses = []
            for raw_stage in stages[:, :-1].unbind(dim=1):
                stage_per_sample = F.smooth_l1_loss(
                    bbox_cxcywh_from_raw(raw_stage),
                    target_cxcywh,
                    reduction="none",
                ).mean(dim=-1)
                stage_losses.append(
                    _weighted_mean(stage_per_sample, sample_weights)
                )
            auxiliary_loss = torch.stack(stage_losses).mean()

        total = (
            self.bbox_weight * bbox_loss
            + self.giou_weight * giou_loss
            + self.iou_weight * iou_loss
            + self.uniqueness_weight * uniqueness_loss
            + self.center_weight * center_loss
            + self.region_weight * region_loss
            + self.ranking_weight * ranking_loss
            + self.auxiliary_bbox_weight * auxiliary_loss
        )
        return {
            "total": total,
            "bbox": bbox_loss,
            "giou": giou_loss,
            "iou_confidence": iou_loss,
            "uniqueness": uniqueness_loss,
            "center_distance": center_loss,
            "region": region_loss,
            "hard_negative_ranking": ranking_loss,
            "auxiliary_bbox": auxiliary_loss,
        }

    def _sample_weights(self, target_bbox: torch.Tensor) -> torch.Tensor:
        sizes = (target_bbox[..., 2:] - target_bbox[..., :2]).clamp_min(0.0)
        area = sizes[..., 0] * sizes[..., 1]
        emphasis = (
            (self.small_object_area_threshold - area)
            / self.small_object_area_threshold
        ).clamp(0.0, 1.0)
        return 1.0 + self.small_object_weight * emphasis


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum() / weights.sum().clamp_min(1e-6)


def _xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    centers = (boxes[..., :2] + boxes[..., 2:]) / 2
    sizes = (boxes[..., 2:] - boxes[..., :2]).clamp_min(0.0)
    return torch.cat([centers, sizes], dim=-1)


def _normalized_center_distance(
    predicted_bbox: torch.Tensor,
    target_bbox: torch.Tensor,
) -> torch.Tensor:
    predicted_center = (predicted_bbox[..., :2] + predicted_bbox[..., 2:]) / 2
    target_center = (target_bbox[..., :2] + target_bbox[..., 2:]) / 2
    squared_distance = (predicted_center - target_center).square().sum(dim=-1)
    enclosing_top_left = torch.minimum(
        predicted_bbox[..., :2],
        target_bbox[..., :2],
    )
    enclosing_bottom_right = torch.maximum(
        predicted_bbox[..., 2:],
        target_bbox[..., 2:],
    )
    diagonal = (
        enclosing_bottom_right - enclosing_top_left
    ).square().sum(dim=-1)
    return squared_distance / diagonal.clamp_min(torch.finfo(predicted_bbox.dtype).eps)


def _build_region_targets(
    target_bbox: torch.Tensor,
    visual_mask: torch.Tensor,
    grid_sizes: list[tuple[int, int]],
) -> torch.Tensor:
    targets = torch.zeros_like(visual_mask, dtype=target_bbox.dtype)
    for index, raw_grid in enumerate(grid_sizes):
        height, width = int(raw_grid[0]), int(raw_grid[1])
        valid_count = int(visual_mask[index].sum().item())
        if height * width != valid_count:
            raise ValueError("grid_size must match valid visual tokens")
        ys = (
            torch.arange(
                height,
                device=target_bbox.device,
                dtype=target_bbox.dtype,
            ) + 0.5
        ) / height
        xs = (
            torch.arange(
                width,
                device=target_bbox.device,
                dtype=target_bbox.dtype,
            ) + 0.5
        ) / width
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        x1, y1, x2, y2 = target_bbox[index]
        inside = (
            (grid_x >= x1) & (grid_x <= x2)
            & (grid_y >= y1) & (grid_y <= y2)
        ).flatten()
        if not inside.any():
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            distances = (
                (grid_x - center_x).square()
                + (grid_y - center_y).square()
            )
            nearest = distances.flatten().argmin()
            inside[nearest] = True
        targets[index, :valid_count] = inside.to(target_bbox.dtype)
    return targets


def _hard_negative_ranking_loss(
    logits: torch.Tensor,
    positives: torch.Tensor,
    visual_mask: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    losses = []
    for index in range(logits.shape[0]):
        positive_logits = logits[index][positives[index] & visual_mask[index]]
        negative_logits = logits[index][~positives[index] & visual_mask[index]]
        if negative_logits.numel() == 0:
            losses.append(logits[index].new_zeros(()))
            continue
        positive_score = positive_logits.mean()
        negative_score = negative_logits.max()
        losses.append(F.relu(float(margin) - positive_score + negative_score))
    return torch.stack(losses)


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch for reproducible head training."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_grounding_head(
    model: GroundingHead,
    train_loader: Iterable[Mapping[str, Any]],
    val_loader: Iterable[Mapping[str, Any]],
    *,
    device: str,
    precision: str,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    output_dir: str | Path,
    loss_config: Optional[Mapping[str, float]] = None,
    resume_path: Optional[str | Path] = None,
    seed: int = 42,
    gradient_clip_norm: float = 1.0,
    warmup_ratio: float = 0.05,
    early_stopping_patience: int = 15,
    checkpoint_top_k: int = 3,
    run_identity: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Train, validate, and save best/last Grounding Head checkpoints."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if not 0.0 <= warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if early_stopping_patience < 0:
        raise ValueError("early_stopping_patience must be non-negative")
    if checkpoint_top_k <= 0:
        raise ValueError("checkpoint_top_k must be positive")
    seed_everything(seed)
    runtime_device = torch.device(device)
    if runtime_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but CUDA is unavailable")

    model = model.to(runtime_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    try:
        batches_per_epoch = len(train_loader)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError(
            "train_loader must define __len__ for warmup scheduling"
        ) from error
    if batches_per_epoch <= 0:
        raise ValueError("Training DataLoader yielded no batches")
    scheduler = _build_warmup_cosine_scheduler(
        optimizer,
        total_steps=max(1, epochs * batches_per_epoch),
        warmup_ratio=warmup_ratio,
    )
    criterion = GroundingLoss(**dict(loss_config or {}))
    use_grad_scaler = (
        runtime_device.type == "cuda"
        and precision.lower() == "fp16"
    )
    try:
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=use_grad_scaler,
        )
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)
    start_epoch = 0
    metric_names = ("composite", "mean_iou", "acc_at_0.5", "acc_at_0.7")
    best_scores = {name: -1.0 for name in metric_names}
    epochs_without_improvement = 0

    if resume_path:
        payload = torch.load(
            Path(resume_path).expanduser(),
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(payload, Mapping) or "state_dict" not in payload:
            raise ValueError("resume checkpoint is not a training checkpoint")
        expected_identity = dict(run_identity or {})
        saved_identity = payload.get("run_identity")
        if expected_identity and saved_identity != expected_identity:
            raise ValueError(
                "resume checkpoint run identity does not match the "
                "controlled run"
            )
        model.load_state_dict(payload["state_dict"])
        if "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if "scheduler_state_dict" in payload:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if "scaler_state_dict" in payload and use_grad_scaler:
            scaler.load_state_dict(payload["scaler_state_dict"])
        start_epoch = int(payload.get("epoch", -1)) + 1
        saved_best_scores = payload.get("best_scores", {})
        if isinstance(saved_best_scores, Mapping):
            for name in metric_names:
                best_scores[name] = float(saved_best_scores.get(name, -1.0))
        else:
            best_scores["mean_iou"] = float(
                payload.get("best_mean_iou", -1.0)
            )
        epochs_without_improvement = int(
            payload.get("epochs_without_improvement", 0)
        )
        if "python_random_state" in payload:
            random.setstate(payload["python_random_state"])
        if "torch_random_state" in payload:
            torch.set_rng_state(payload["torch_random_state"])
        if (
            runtime_device.type == "cuda"
            and "cuda_random_state_all" in payload
        ):
            torch.cuda.set_rng_state_all(payload["cuda_random_state_all"])

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    history_path = output / "training_history.jsonl"
    best_path = output / "grounding_head.pth"
    last_path = output / "grounding_head_last.pth"
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    aliases = {
        "composite": best_path,
        "mean_iou": output / "grounding_head_best_mean_iou.pth",
        "acc_at_0.5": output / "grounding_head_best_acc05.pth",
        "acc_at_0.7": output / "grounding_head_best_acc07.pth",
    }
    ranked: dict[str, list[tuple[float, Path]]] = {
        name: [] for name in metric_names
    }
    if start_epoch == 0 and history_path.exists():
        history_path.unlink()
    autocast = _autocast_context(runtime_device, precision)

    epochs_completed = 0
    stopped_early = False
    for epoch in range(start_epoch, epochs):
        model.train()
        train_totals: Dict[str, float] = {}
        batches = 0
        for batch in train_loader:
            prepared = _move_batch(batch, runtime_device)
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                outputs = model(
                    prepared["visual_features"],
                    prepared["text_token_ids"],
                    visual_mask=prepared["visual_mask"],
                    grid_sizes=batch["grid_sizes"],
                )
                losses = criterion(
                    outputs,
                    prepared["bbox"],
                    prepared["is_unique_target"],
                    visual_mask=prepared["visual_mask"],
                    grid_sizes=batch["grid_sizes"],
                )
            scaler.scale(losses["total"]).backward()
            if gradient_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    gradient_clip_norm,
                )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            batches += 1
            for name, value in losses.items():
                train_totals[name] = train_totals.get(name, 0.0) + float(
                    value.detach().item()
                )
        if batches == 0:
            raise ValueError("Training DataLoader yielded no batches")
        validation = evaluate_grounding_head(
            model,
            val_loader,
            device=device,
            precision=precision,
            criterion=criterion,
        )
        validation["composite"] = grounding_composite_score(validation)
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": {
                key: value / batches
                for key, value in train_totals.items()
            },
            "validation": validation,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        improved_metrics = []
        for metric_name in metric_names:
            score = float(validation[metric_name])
            if score > best_scores[metric_name]:
                best_scores[metric_name] = score
                improved_metrics.append(metric_name)
        if "composite" in improved_metrics:
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        deployment = _deployment_checkpoint_payload(
            model,
            epoch,
            best_scores,
            validation,
        )
        for metric_name in improved_metrics:
            torch.save(deployment, aliases[metric_name])
        for metric_name in metric_names:
            score = float(validation[metric_name])
            _update_ranked_checkpoints(
                ranked[metric_name],
                score=score,
                metric_name=metric_name,
                epoch=epoch,
                payload=deployment,
                checkpoint_dir=checkpoint_dir,
                top_k=checkpoint_top_k,
            )
        checkpoint = _checkpoint_payload(
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_scores,
            validation,
            epochs_without_improvement,
            run_identity=run_identity,
        )
        torch.save(checkpoint, last_path)
        epochs_completed += 1
        logger.info(
            "Epoch %d/%d: loss=%.4f mean_iou=%.4f acc@0.5=%.4f",
            epoch + 1,
            epochs,
            train_totals["total"] / batches,
            validation["mean_iou"],
            validation["acc_at_0.5"],
        )
        if (
            early_stopping_patience > 0
            and epochs_without_improvement >= early_stopping_patience
        ):
            logger.info(
                "Early stopping at epoch %d after %d epochs without "
                "composite improvement",
                epoch + 1,
                epochs_without_improvement,
            )
            stopped_early = True
            break

    return {
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "best_checkpoints": {
            name: str(path) for name, path in aliases.items()
        },
        "best_mean_iou": best_scores["mean_iou"],
        "best_scores": best_scores,
        "selection_metric": "composite",
        "epochs_completed": epochs_completed,
        "stopped_early": stopped_early,
        "run_identity": dict(run_identity or {}),
    }


@torch.inference_mode()
def evaluate_grounding_head(
    model: GroundingHead,
    data_loader: Iterable[Mapping[str, Any]],
    *,
    device: str,
    precision: str,
    criterion: Optional[GroundingLoss] = None,
    failure_limit: int = 0,
) -> Dict[str, Any]:
    """Evaluate one head using canonical VRSBench grounding metrics."""
    runtime_device = torch.device(device)
    model = model.to(runtime_device)
    model.eval()
    metric = StratifiedGroundingMetricAccumulator(
        failure_limit=failure_limit,
    )
    loss_sum = 0.0
    batches = 0
    autocast = _autocast_context(runtime_device, precision)

    for batch in data_loader:
        prepared = _move_batch(batch, runtime_device)
        with autocast():
            outputs = model(
                prepared["visual_features"],
                prepared["text_token_ids"],
                visual_mask=prepared["visual_mask"],
                grid_sizes=batch["grid_sizes"],
            )
            predicted_bbox = bbox_from_raw(outputs["bbox_raw"])
            if criterion is not None:
                loss_sum += float(criterion(
                    outputs,
                    prepared["bbox"],
                    prepared["is_unique_target"],
                    visual_mask=prepared["visual_mask"],
                    grid_sizes=batch["grid_sizes"],
                )["total"].item())
        metric.update(
            predicted_bbox,
            prepared["bbox"],
            outputs["uniqueness_logit"].sigmoid(),
            prepared["is_unique_target"],
            metadata=batch.get("metadata", [
                {
                    "sample_id": sample_id,
                    "referring_expression": "",
                    "object_class": "",
                }
                for sample_id in batch.get("sample_ids", [])
            ]),
        )
        batches += 1
    results = metric.compute()
    if criterion is not None:
        results["loss"] = loss_sum / max(1, batches)
    return results


def _move_batch(
    batch: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    return {
        "visual_features": batch["visual_features"].to(device),
        "visual_mask": batch["visual_mask"].to(device),
        "text_token_ids": batch["text_token_ids"].to(device),
        "bbox": batch["bbox"].to(device),
        "is_unique_target": batch["is_unique_target"].to(device),
    }


def _autocast_context(
    device: torch.device,
    precision: str,
):
    normalized = precision.lower()
    if device.type != "cuda" or normalized == "fp32":
        return nullcontext
    if normalized == "fp16":
        return lambda: torch.autocast("cuda", dtype=torch.float16)
    if normalized == "bf16":
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    raise ValueError("precision must be fp32, fp16, or bf16")


def grounding_composite_score(metrics: Mapping[str, Any]) -> float:
    """Balance overall overlap with thresholded localization quality."""
    return (
        0.40 * float(metrics["mean_iou"])
        + 0.35 * float(metrics["acc_at_0.5"])
        + 0.25 * float(metrics["acc_at_0.7"])
    )


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = int(round(total_steps * warmup_ratio))

    def schedule(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-8, float(step + 1) / warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def _update_ranked_checkpoints(
    ranked: list[tuple[float, Path]],
    *,
    score: float,
    metric_name: str,
    epoch: int,
    payload: Mapping[str, Any],
    checkpoint_dir: Path,
    top_k: int,
) -> None:
    if len(ranked) >= top_k and score <= ranked[-1][0]:
        return
    safe_name = metric_name.replace("@", "at").replace(".", "_")
    path = checkpoint_dir / f"{safe_name}-epoch-{epoch + 1:03d}.pth"
    torch.save(dict(payload), path)
    ranked.append((score, path))
    ranked.sort(key=lambda item: item[0], reverse=True)
    while len(ranked) > top_k:
        _, stale_path = ranked.pop()
        stale_path.unlink(missing_ok=True)


def _checkpoint_payload(
    model: GroundingHead,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    best_scores: Mapping[str, float],
    validation: Mapping[str, Any],
    epochs_without_improvement: int,
    *,
    run_identity: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    payload = {
        "state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "model_config": model.model_config,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "best_mean_iou": float(best_scores.get("mean_iou", -1.0)),
        "best_scores": dict(best_scores),
        "epochs_without_improvement": epochs_without_improvement,
        "validation_metrics": dict(validation),
        "run_identity": dict(run_identity or {}),
        "python_random_state": random.getstate(),
        "torch_random_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_random_state_all"] = torch.cuda.get_rng_state_all()
    if hasattr(model, "text_vocabulary"):
        payload["text_vocabulary"] = dict(model.text_vocabulary)
    return payload


def _deployment_checkpoint_payload(
    model: GroundingHead,
    epoch: int,
    best_scores: Mapping[str, float],
    validation: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return a compact inference checkpoint without optimizer state."""
    payload = {
        "state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "model_config": model.model_config,
        "epoch": epoch,
        "best_mean_iou": float(best_scores.get("mean_iou", -1.0)),
        "best_scores": dict(best_scores),
        "validation_metrics": dict(validation),
    }
    if hasattr(model, "text_vocabulary"):
        payload["text_vocabulary"] = dict(model.text_vocabulary)
    return payload
