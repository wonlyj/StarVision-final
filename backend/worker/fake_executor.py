"""Deterministic eight-module executor for CI and frontend development."""

from __future__ import annotations

from typing import Any, Dict

from backend.domain.execution import (
    ExecutionOutcome,
    ExecutionRequest,
    TaskExecutor,
)
from backend.domain.module_catalog import MODULE_CATALOG
from backend.worker.result_adapter import ResultAdapter
from orchestrator.src.execution import ExecutionStep, TaskPlan
from orchestrator.src.execution_hooks import CancellationToken, ExecutionObserver


_PNG_1X1_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB"
    "AScY42YAAAAASUVORK5CYII="
)


class FakeTaskExecutor(TaskExecutor):
    """Exercise the production execution seam without importing model code."""

    registry_names = tuple(MODULE_CATALOG)

    def __init__(self, result_adapter: ResultAdapter) -> None:
        self.result_adapter = result_adapter

    def execute(
        self,
        request: ExecutionRequest,
        observer: ExecutionObserver,
        cancellation: CancellationToken,
    ) -> ExecutionOutcome:
        """Execute one deterministic module result through production seams."""
        cancellation.raise_if_cancelled()
        module_name = request.task.requested_module or "image_captioning"
        step_id = f"step_{request.task.task_id[4:16]}"
        plan = TaskPlan(
            tool_name=module_name,
            inputs={},
            task_id=step_id,
            label=module_name,
        )
        observer.on_plan_created([plan])
        observer.on_step_started(plan)
        raw = _fake_result(module_name, request.task.parameters or {})
        step = ExecutionStep(
            plan=plan,
            status="success",
            result=raw,
            duration_ms=1.0,
        )
        observer.on_step_finished(step)
        normalized = self.result_adapter.adapt(
            request.task,
            step_id,
            module_name,
            raw,
        )
        return ExecutionOutcome(
            response=normalized.summary,
            results=(normalized,),
            plan=(plan.to_dict(),),
            metadata={"mock": True},
        )


def _fake_result(module_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
    common = {
        "status": "success",
        "module": module_name,
        "module_version": "fake-1.0",
        "inference_time_ms": 1.0,
    }
    results: Dict[str, Dict[str, Any]] = {
        "change_detection": {
            "change_mask_data": {
                "mask_base64": _PNG_1X1_BASE64,
                "shape": [1, 1],
                "classes": [0, 1],
            },
            "changed_objects": [],
            "estimated_miou": 1.0,
        },
        "change_captioning": {
            "caption": "两期影像之间存在可见变化。",
            "language": parameters.get("language", "zh"),
            "word_count": 1,
        },
        "image_captioning": {
            "caption": "这是一幅遥感影像。",
            "language": parameters.get("language", "zh"),
            "word_count": 1,
            "style": parameters.get("style", "detailed"),
        },
        "visual_qa": {
            "answer": "测试答案",
            "question_type": parameters.get("question_type", "scene"),
            "confidence": 1.0,
            "refusal": False,
        },
        "visual_grounding": {
            "bbox": [0.1, 0.1, 0.9, 0.9],
            "bbox_type": "horizontal",
            "iou_confidence": 1.0,
            "is_unique_target": True,
            "referring_expression": parameters.get(
                "referring_expression", "target"
            ),
            "annotated_image_base64": _PNG_1X1_BASE64,
        },
        "object_counting": {
            "count": 1,
            "object_type": parameters.get("object_type", "object"),
            "confidence": 1.0,
            "counting_mode": parameters.get("counting_mode", "overall"),
            "detection_details": [],
            "applied_attribute_filters": parameters.get(
                "attribute_filters", {}
            ),
            "applied_region_bbox": parameters.get("region_bbox"),
            "inference_strategy": "direct",
            "processed_tiles": 1,
            "annotated_image_base64": _PNG_1X1_BASE64,
        },
        "scene_classification": {
            "label": "harbor",
            "label_index": 18,
            "confidence": 1.0,
            "top_k": [{"label": "harbor", "confidence": 1.0}],
            "label_map_id": "nwpu-resisc45-v1",
        },
        "semantic_segmentation": {
            "mask_png_base64": _PNG_1X1_BASE64,
            "preview_png_base64": _PNG_1X1_BASE64,
            "overlay_png_base64": _PNG_1X1_BASE64,
            "width": 1,
            "height": 1,
            "class_statistics": [],
            "label_map_id": "isprs-potsdam-6class-v1",
        },
    }
    if (
        module_name == "object_counting"
        and parameters.get("region_bbox") is None
    ):
        results[module_name].pop("applied_region_bbox", None)
    return {**common, **results[module_name]}
