"""Bounding-box metrics for visual grounding."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Mapping, Sequence
import re

import torch


def aligned_box_iou(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Compute IoU for aligned xyxy box pairs."""
    if predicted.shape != target.shape or predicted.shape[-1] != 4:
        raise ValueError("predicted and target must have matching [..., 4] shape")
    top_left = torch.maximum(predicted[..., :2], target[..., :2])
    bottom_right = torch.minimum(predicted[..., 2:], target[..., 2:])
    intersection_size = (bottom_right - top_left).clamp_min(0.0)
    intersection = intersection_size[..., 0] * intersection_size[..., 1]
    predicted_size = (predicted[..., 2:] - predicted[..., :2]).clamp_min(0.0)
    target_size = (target[..., 2:] - target[..., :2]).clamp_min(0.0)
    predicted_area = predicted_size[..., 0] * predicted_size[..., 1]
    target_area = target_size[..., 0] * target_size[..., 1]
    union = predicted_area + target_area - intersection
    return intersection / union.clamp_min(torch.finfo(predicted.dtype).eps)


def generalized_box_iou_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Return mean aligned generalized-IoU loss."""
    return (1.0 - aligned_generalized_box_iou(predicted, target)).mean()


def aligned_generalized_box_iou(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Compute generalized IoU for aligned xyxy box pairs."""
    iou = aligned_box_iou(predicted, target)
    enclosing_top_left = torch.minimum(
        predicted[..., :2],
        target[..., :2],
    )
    enclosing_bottom_right = torch.maximum(
        predicted[..., 2:],
        target[..., 2:],
    )
    enclosing_size = (
        enclosing_bottom_right - enclosing_top_left
    ).clamp_min(0.0)
    enclosing_area = enclosing_size[..., 0] * enclosing_size[..., 1]

    predicted_size = (predicted[..., 2:] - predicted[..., :2]).clamp_min(0.0)
    target_size = (target[..., 2:] - target[..., :2]).clamp_min(0.0)
    intersection_size = (
        torch.minimum(predicted[..., 2:], target[..., 2:])
        - torch.maximum(predicted[..., :2], target[..., :2])
    ).clamp_min(0.0)
    intersection = intersection_size[..., 0] * intersection_size[..., 1]
    union = (
        predicted_size[..., 0] * predicted_size[..., 1]
        + target_size[..., 0] * target_size[..., 1]
        - intersection
    )
    giou = iou - (
        enclosing_area - union
    ) / enclosing_area.clamp_min(torch.finfo(predicted.dtype).eps)
    return giou


class GroundingMetricAccumulator:
    """Accumulate Acc@0.5, Acc@0.7, Mean IoU, and uniqueness accuracy."""

    def __init__(self) -> None:
        self.count = 0
        self.iou_sum = 0.0
        self.acc_05 = 0
        self.acc_07 = 0
        self.unique_correct = 0

    def update(
        self,
        predicted_bbox: torch.Tensor,
        target_bbox: torch.Tensor,
        predicted_unique: torch.Tensor,
        target_unique: torch.Tensor,
    ) -> None:
        ious = aligned_box_iou(
            predicted_bbox.detach().float().cpu(),
            target_bbox.detach().float().cpu(),
        )
        unique = predicted_unique.detach().float().cpu() >= 0.5
        target = target_unique.detach().float().cpu() >= 0.5
        self.count += int(ious.numel())
        self.iou_sum += float(ious.sum().item())
        self.acc_05 += int((ious >= 0.5).sum().item())
        self.acc_07 += int((ious >= 0.7).sum().item())
        self.unique_correct += int((unique == target).sum().item())

    def compute(self) -> Dict[str, float | int]:
        if self.count == 0:
            raise ValueError("No samples were accumulated")
        return {
            "samples": self.count,
            "acc_at_0.5": self.acc_05 / self.count,
            "acc_at_0.7": self.acc_07 / self.count,
            "mean_iou": self.iou_sum / self.count,
            "uniqueness_accuracy": self.unique_correct / self.count,
        }


class StratifiedGroundingMetricAccumulator(GroundingMetricAccumulator):
    """Accumulate canonical metrics plus failure-oriented strata."""

    def __init__(self, *, failure_limit: int = 0) -> None:
        super().__init__()
        self.failure_limit = max(0, int(failure_limit))
        self._groups: dict[str, dict[str, GroundingMetricAccumulator]] = (
            defaultdict(dict)
        )
        self._failures: list[dict[str, Any]] = []

    def update(
        self,
        predicted_bbox: torch.Tensor,
        target_bbox: torch.Tensor,
        predicted_unique: torch.Tensor,
        target_unique: torch.Tensor,
        *,
        metadata: Sequence[Mapping[str, Any]],
    ) -> None:
        if len(metadata) != int(predicted_bbox.shape[0]):
            raise ValueError("metadata length must match batch size")
        super().update(
            predicted_bbox,
            target_bbox,
            predicted_unique,
            target_unique,
        )
        predicted_cpu = predicted_bbox.detach().float().cpu()
        target_cpu = target_bbox.detach().float().cpu()
        predicted_unique_cpu = predicted_unique.detach().float().cpu()
        target_unique_cpu = target_unique.detach().float().cpu()
        ious = aligned_box_iou(predicted_cpu, target_cpu)

        for index, values in enumerate(metadata):
            target = target_cpu[index]
            width, height = (target[2:] - target[:2]).clamp_min(0.0)
            area = float((width * height).item())
            expression = str(values.get("referring_expression", ""))
            groups = {
                "target_size": _target_size_bucket(area),
                "uniqueness": (
                    "unique"
                    if bool(target_unique_cpu[index].item() >= 0.5)
                    else "non_unique"
                ),
                "relation": _relation_bucket(expression),
                "object_class": str(
                    values.get("object_class") or "unknown"
                ).strip().lower(),
            }
            for dimension, label in groups.items():
                accumulator = self._groups[dimension].setdefault(
                    label,
                    GroundingMetricAccumulator(),
                )
                accumulator.update(
                    predicted_cpu[index:index + 1],
                    target_cpu[index:index + 1],
                    predicted_unique_cpu[index:index + 1],
                    target_unique_cpu[index:index + 1],
                )

            iou = float(ious[index].item())
            if self.failure_limit and iou < 0.5:
                self._failures.append({
                    "sample_id": str(values.get("sample_id", "")),
                    "object_class": groups["object_class"],
                    "referring_expression": expression,
                    "target_size": groups["target_size"],
                    "relation": groups["relation"],
                    "is_unique_target": groups["uniqueness"] == "unique",
                    "iou": iou,
                    "target_bbox": target.tolist(),
                    "predicted_bbox": predicted_cpu[index].tolist(),
                })

    def compute(self) -> Dict[str, Any]:
        results: Dict[str, Any] = dict(super().compute())
        results["stratified"] = {
            dimension: {
                label: accumulator.compute()
                for label, accumulator in sorted(groups.items())
            }
            for dimension, groups in sorted(self._groups.items())
        }
        if self.failure_limit:
            results["failures"] = sorted(
                self._failures,
                key=lambda item: item["iou"],
            )[:self.failure_limit]
        return results


def _target_size_bucket(area: float) -> str:
    if area < 0.01:
        return "tiny"
    if area < 0.04:
        return "small"
    if area < 0.16:
        return "medium"
    return "large"


def _relation_bucket(expression: str) -> str:
    normalized = expression.lower()
    relative_terms = (
        " left of ", " right of ", " above ", " below ",
        " near ", " next to ", " between ", " larger ", " smaller ",
        "左边的", "右边的", "上方的", "下方的", "附近", "之间",
    )
    if any(term in f" {normalized} " for term in relative_terms):
        return "relative_relation"
    absolute_pattern = re.compile(
        r"\b(left|right|upper|lower|top|bottom|center|middle|corner|edge|"
        r"north|south|east|west)\b|左侧|右侧|上方|下方|中央|中心|角落|边缘",
        flags=re.IGNORECASE,
    )
    if absolute_pattern.search(normalized):
        return "absolute_spatial"
    return "attribute_only"
