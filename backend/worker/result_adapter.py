"""Normalize module outputs and externalize large binary artifacts."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any, Dict, List

from backend.application.resource_services import ArtifactService
from backend.domain.execution import ModuleExecutionFailure, NormalizedStepResult
from backend.domain.models import TaskSnapshot


class ResultAdapter:
    """Translate stable module JSON into the browser-safe Web result union."""

    def __init__(self, artifact_service: ArtifactService) -> None:
        self.artifact_service = artifact_service

    def adapt(
        self,
        task: TaskSnapshot,
        step_id: str,
        module_name: str,
        raw_result: Dict[str, Any],
    ) -> NormalizedStepResult:
        """Normalize one successful module output for browser delivery."""
        if raw_result.get("status", "error") != "success":
            raise ModuleExecutionFailure(
                "MODULE_REPORTED_ERROR",
                str(raw_result.get("error") or "模块报告执行失败。"),
            )

        data = deepcopy(raw_result)
        for key in (
            "status",
            "module",
            "module_version",
            "error",
            "error_type",
        ):
            data.pop(key, None)
        artifacts: List[Dict[str, Any]] = []

        if module_name == "change_detection":
            mask_data = data.get("change_mask_data")
            if isinstance(mask_data, dict):
                encoded = mask_data.pop("mask_base64", None)
                legacy_encoded = mask_data.pop("mask_image_base64", None)
                if not isinstance(encoded, str) or not encoded:
                    encoded = legacy_encoded
                if isinstance(encoded, str) and encoded:
                    artifacts.append(self._create_png(
                        task,
                        step_id,
                        "change_mask",
                        encoded,
                    ))
        elif module_name == "semantic_segmentation":
            for field, kind in (
                ("mask_png_base64", "segmentation_mask"),
                ("preview_png_base64", "segmentation_preview"),
                ("overlay_png_base64", "segmentation_overlay"),
            ):
                encoded = data.pop(field, None)
                if isinstance(encoded, str) and encoded:
                    artifacts.append(self._create_png(
                        task, step_id, kind, encoded
                    ))
        elif module_name in {"object_counting", "visual_grounding"}:
            encoded = data.pop("annotated_image_base64", None)
            if isinstance(encoded, str) and encoded:
                kind = (
                    "counting_overlay"
                    if module_name == "object_counting"
                    else "grounding_overlay"
                )
                artifacts.append(self._create_png(
                    task, step_id, kind, encoded
                ))

        data = _remove_server_paths(data)
        return NormalizedStepResult(
            step_id=step_id,
            module_name=module_name,
            status="success",
            summary=_summary(module_name, data),
            data=data,
            artifacts=tuple(artifacts),
        )

    def _create_png(
        self,
        task: TaskSnapshot,
        step_id: str,
        kind: str,
        encoded: str,
    ) -> Dict[str, Any]:
        artifact = self.artifact_service.create_png_base64(
            task.session_id,
            task.task_id,
            step_id,
            kind,
            encoded,
        )
        return {
            "artifact_id": artifact.artifact_id,
            "kind": artifact.kind,
            "media_type": artifact.media_type,
            "size_bytes": artifact.size_bytes,
            "sha256": artifact.sha256,
            "width": artifact.width,
            "height": artifact.height,
            "download_url": (
                f"/api/v1/artifacts/{artifact.artifact_id}/content"
            ),
        }


def _remove_server_paths(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _remove_server_paths(item)
            for key, item in value.items()
            if "path" not in key.lower() and not _looks_like_path(item)
        }
    if isinstance(value, list):
        return [_remove_server_paths(item) for item in value]
    return value


def _looks_like_path(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.replace("\\", "/")
    return bool(
        re.match(r"^[A-Za-z]:[\\/]", value)
        or value.startswith(("/", "\\\\"))
        or normalized.startswith("../")
        or "/../" in normalized
    )


def _summary(module_name: str, data: Dict[str, Any]) -> str:
    if module_name == "scene_classification":
        return f"场景分类结果：{data.get('label', '未知')}。"
    if module_name == "object_counting":
        return f"目标计数结果：{data.get('count', 0)}。"
    if module_name in {"image_captioning", "change_captioning"}:
        return str(data.get("caption") or "已生成影像描述。")
    if module_name == "visual_qa":
        return str(data.get("answer") or "已完成视觉问答。")
    if module_name == "visual_grounding":
        return "已定位文本指代目标。"
    if module_name == "change_detection":
        return "是" if _has_detected_change(data) else "否"
    if module_name == "semantic_segmentation":
        return "已完成六类地物语义分割。"
    return "模块执行完成。"


def _has_detected_change(data: Dict[str, Any]) -> bool:
    """Return whether canonical class statistics contain changed pixels."""
    mask_data = data.get("change_mask_data")
    if not isinstance(mask_data, dict):
        return False
    classes = mask_data.get("classes")
    if not isinstance(classes, list):
        return False
    for item in classes:
        if not isinstance(item, dict):
            continue
        is_change_class = (
            item.get("id") == 1
            or str(item.get("name", "")).lower() == "change"
        )
        if not is_change_class:
            continue
        pixel_count = item.get("pixel_count", 0)
        if (
            isinstance(pixel_count, (int, float))
            and not isinstance(pixel_count, bool)
            and pixel_count > 0
        ):
            return True
    return False
