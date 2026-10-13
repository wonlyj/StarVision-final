"""Change detection task module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import logging

from modules.base_module import BaseModule
from modules.change_detection.src.model import (
    MissingWeightsDetector,
    MockTinyCDDetector,
    load_tinycd_lite,
)
from modules.change_detection.src.utils import (
    load_rgb_image,
    mask_to_png_base64,
    parse_input_size,
    parse_return_mask_image,
    parse_threshold,
    reject_unknown_inputs,
    summarize_changed_objects,
    summarize_classes,
)


logger = logging.getLogger(__name__)
MODULE_ROOT = Path(__file__).resolve().parents[1]


class ChangeDetectionModule(BaseModule):
    """Detect binary pixel-level changes from two temporal images."""

    module_name = "change_detection"
    description = "Detects binary pixel-level changes between two remote-sensing images."
    version = "0.1.0"
    input_schema = {
        "type": "object",
        "required": ["image_t1", "image_t2"],
        "properties": {
            "image_t1": {
                "type": "string",
                "description": "时相1图像路径（早期）",
            },
            "image_t2": {
                "type": "string",
                "description": "时相2图像路径（晚期）",
            },
            "return_mask_image": {
                "type": "boolean",
                "default": True,
                "description": "是否返回 base64 编码的掩码图像",
            },
            "confidence_threshold": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "default": 0.5,
            },
        },
        "additionalProperties": False,
    }
    output_schema = {
        "type": "object",
        "required": [
            "status",
            "module",
            "module_version",
            "inference_time_ms",
            "change_mask_data",
        ],
        "properties": {
            "status": {
                "type": "string",
                "enum": ["success", "error"],
            },
            "module": {"type": "string"},
            "module_version": {"type": "string"},
            "inference_time_ms": {"type": "number"},
            "change_mask_data": {
                "type": "object",
                "description": "变化掩码数据",
                "required": ["mask_array_shape", "classes"],
                "properties": {
                    "mask_base64": {
                        "type": "string",
                        "description": (
                            "base64编码的二值PNG预览（0=背景,255=变化）"
                        ),
                    },
                    "mask_array_shape": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "classes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "integer"},
                                "name": {"type": "string"},
                                "pixel_count": {"type": "integer"},
                            },
                        },
                    },
                },
            },
            "changed_objects": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["class_name", "count"],
                    "properties": {
                        "class_name": {
                            "type": "string",
                            "enum": ["road", "building"],
                        },
                        "count": {"type": "integer", "minimum": 0},
                        "bbox_list": {
                            "type": "array",
                            "items": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 4,
                                "maxItems": 4,
                            },
                        },
                        "total_area_pixels": {"type": "integer"},
                    },
                },
            },
            "estimated_miou": {
                "type": "number",
                "description": "模型置信度估计的MIoU",
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "error": {"type": "string"},
            "error_type": {"type": "string"},
        },
    }
    supported_datasets = ["LEVIR-MCI"]
    weight_files = {"detector": "weights/change_detector.pth"}

    def _load_model(self):
        """Load a mock detector or a checkpoint-backed TinyCD-Lite model."""
        if self.config.get("mock_mode", False):
            logger.info("[change_detection] Using deterministic mock detector")
            return MockTinyCDDetector()

        checkpoint_path = self._checkpoint_path()
        if checkpoint_path.is_file():
            return load_tinycd_lite(checkpoint_path, self.device)
        return MissingWeightsDetector(checkpoint_path)

    def preprocess(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Load and validate dual-temporal inputs."""
        reject_unknown_inputs(inputs, self.input_schema)
        size = parse_input_size(self.config.get("input_size", [256, 256]))
        threshold = parse_threshold(
            inputs,
            float(self.config.get("confidence_threshold", 0.5)),
        )
        image_t1 = load_rgb_image(inputs["image_t1"], "image_t1", size)
        image_t2 = load_rgb_image(inputs["image_t2"], "image_t2", size)
        return {
            "image_t1": image_t1,
            "image_t2": image_t2,
            "confidence_threshold": threshold,
            "return_mask_image": parse_return_mask_image(inputs),
        }

    def infer(self, processed_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Run the detector and return raw mask outputs."""
        return self.model.predict(
            processed_inputs["image_t1"],
            processed_inputs["image_t2"],
            processed_inputs["confidence_threshold"],
        )

    def postprocess(
        self,
        raw_outputs: Dict[str, Any],
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Convert a raw class mask into the canonical output schema."""
        mask = raw_outputs["mask"]
        change_mask_data: Dict[str, Any] = {
            "mask_array_shape": [int(mask.shape[0]), int(mask.shape[1])],
            "classes": summarize_classes(mask),
        }
        if inputs.get("return_mask_image", True):
            change_mask_data["mask_base64"] = mask_to_png_base64(mask)

        return {
            "change_mask_data": change_mask_data,
            "changed_objects": summarize_changed_objects(mask),
            "estimated_miou": float(raw_outputs["estimated_miou"]),
        }

    def _checkpoint_path(self) -> Path:
        """Resolve the configured checkpoint path without hardcoding datasets."""
        value = self.config.get("checkpoint", self.weight_files["detector"])
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = MODULE_ROOT / path
        return path.resolve()
