"""Task module discovery and registration."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Dict, Optional, Tuple
import logging

from modules.base_module import BaseModule


logger = logging.getLogger(__name__)

MODULE_SPECS: Dict[str, Tuple[str, str]] = {
    "change_detection": (
        "modules.change_detection.src.module",
        "ChangeDetectionModule",
    ),
    "change_captioning": (
        "modules.change_captioning.src.module",
        "ChangeCaptioningModule",
    ),
    "image_captioning": (
        "modules.image_captioning.src.module",
        "ImageCaptioningModule",
    ),
    "visual_qa": (
        "modules.visual_qa.src.module",
        "VisualQAModule",
    ),
    "visual_grounding": (
        "modules.visual_grounding.src.module",
        "VisualGroundingModule",
    ),
    "object_counting": (
        "modules.object_counting.src.module",
        "ObjectCountingModule",
    ),
    "scene_classification": (
        "modules.scene_classification.src.module",
        "SceneClassificationModule",
    ),
    "semantic_segmentation": (
        "modules.semantic_segmentation.src.module",
        "SemanticSegmentationModule",
    ),
}


class ModuleRegistrationError(RuntimeError):
    """Raised when an enabled module cannot be registered."""


def register_all_modules(
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
    registry=None,
    strict: bool = False,
):
    """
    Discover and register enabled task modules.

    During parallel development, missing module implementations are reported
    and skipped unless ``strict`` is enabled.
    """
    if registry is None:
        from orchestrator.src.tool_registry import get_registry
        registry = get_registry()

    configs = configs or {}
    errors = []

    for module_name, (module_path, class_name) in MODULE_SPECS.items():
        if configs and module_name not in configs:
            continue
        module_config = dict(configs.get(module_name, {}))
        if not module_config.get("enabled", True):
            continue
        if registry.get(module_name) is not None:
            continue

        try:
            imported = import_module(module_path)
            module_class = getattr(imported, class_name)
            if not issubclass(module_class, BaseModule):
                raise TypeError(
                    f"{class_name} must inherit modules.base_module.BaseModule"
                )
            registry.register(module_class(module_config))
        except Exception as error:
            message = f"{module_name}: {error}"
            errors.append(message)
            logger.warning("[Modules] Cannot register %s", message)

    if errors and strict:
        raise ModuleRegistrationError(
            "Failed to register enabled modules:\n- "
            + "\n- ".join(errors)
        )
    return registry


__all__ = [
    "BaseModule",
    "MODULE_SPECS",
    "ModuleRegistrationError",
    "register_all_modules",
]
