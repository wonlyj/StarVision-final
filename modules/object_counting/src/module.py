"""Object-counting task module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import math

import torch
from jsonschema import Draft7Validator

from modules.base_module import BaseModule
from modules.object_counting.src.model import (
    DEFAULT_CLASS_NAMES,
    DeterministicMockDetector,
    MultiScaleObjectDetector,
    TinyObjectDetector,
    load_detector_checkpoint,
)
from modules.object_counting.src.runtime_postprocessing import (
    filter_detections_by_bbox,
    score_detections_by_color,
    suppress_nested_detections,
)
from modules.object_counting.src.runtime_tiling import (
    inspect_oriented_image_size,
    iter_tile_tensors,
    plan_tile_windows,
    remap_tile_detections,
)
from modules.object_counting.src.utils import (
    decode_detector_outputs,
    filter_detections_by_region,
    load_image_tensor,
    non_max_suppression,
    parse_input_size,
    resolve_class_index,
    validate_detection,
)
from shared.object_labels import normalize_object_type
from shared.attribute_filters import SUPPORTED_COLOR_FILTERS
from shared.visualization import render_bounding_boxes_png_base64


MODULE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ObjectCountingModule(BaseModule):
    """Count instances of a requested object category in a remote-sensing image."""

    module_name = "object_counting"
    description = (
        "统计遥感图像中指定类型目标的数量，支持整图、区域和推理计数模式"
    )
    version = "0.3.0"

    input_schema = {
        "type": "object",
        "required": ["image", "object_type"],
        "properties": {
            "image": {"type": "string", "description": "遥感图像路径"},
            "object_type": {
                "type": "string",
                "description": (
                    "目标类型，如 'vehicle', 'ship', 'building', "
                    "'aircraft', 'harbor'"
                ),
            },
            "region": {
                "type": "string",
                "description": (
                    "可选：指定区域（自然语言描述），不填则计数整张图像"
                ),
            },
            "counting_mode": {
                "type": "string",
                "enum": ["overall", "regional", "with_reasoning"],
                "default": "overall",
                "description": (
                    "overall=整图计数, regional=区域计数, "
                    "with_reasoning=需推理的计数"
                ),
            },
            "region_bbox": {
                "type": "array",
                "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "minItems": 4,
                "maxItems": 4,
                "description": "Optional normalized [x1, y1, x2, y2] region",
            },
            "attribute_filters": {
                "type": "object",
                "properties": {
                    "color": {
                        "type": "string",
                        "enum": list(SUPPORTED_COLOR_FILTERS),
                    },
                },
                "required": ["color"],
                "additionalProperties": False,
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
            "count",
            "object_type",
        ],
        "properties": {
            "status": {"type": "string", "enum": ["success", "error"]},
            "module": {"type": "string"},
            "module_version": {"type": "string"},
            "inference_time_ms": {"type": "number"},
            "count": {
                "type": "integer",
                "minimum": 0,
                "description": "目标数量",
            },
            "object_type": {"type": "string"},
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "counting_mode": {"type": "string"},
            "detection_details": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "bbox": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                        "confidence": {"type": "number"},
                        "color_confidence": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                        },
                        "combined_confidence": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                        },
                    },
                },
                "description": "逐目标检测详情（可选）",
            },
            "applied_attribute_filters": {
                "type": "object",
                "properties": {"color": {"type": "string"}},
                "additionalProperties": False,
            },
            "color_filter_summary": {
                "type": "object",
                "properties": {
                    "requested_color": {"type": "string"},
                    "candidate_count": {"type": "integer", "minimum": 0},
                    "matched_count": {"type": "integer", "minimum": 0},
                    "score_threshold": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                },
                "additionalProperties": False,
            },
            "applied_region_bbox": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
            },
            "annotated_image_base64": {"type": "string"},
            "inference_strategy": {
                "type": "string",
                "enum": ["direct", "tiled"],
            },
            "processed_tiles": {"type": "integer", "minimum": 1},
            "error": {"type": "string"},
            "error_type": {"type": "string"},
        },
        "allOf": [{
            "if": {"properties": {"status": {"const": "success"}}},
            "then": {
                "required": [
                    "annotated_image_base64",
                    "inference_strategy",
                    "processed_tiles",
                ]
            },
        }],
    }

    supported_datasets = ["VRSBench", "MME-RealWorld"]
    weight_files = {"detector": "weights/object_detector.pth"}

    def _load_model(self) -> Any:
        """Load an explicit mock detector or a trained production checkpoint."""
        if bool(self.config.get("mock_mode", False)):
            return DeterministicMockDetector()

        checkpoint = self._resolve_checkpoint_path()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                "Object-counting detector checkpoint not found: "
                f"{checkpoint}. Set mock_mode=true only for interface tests."
            )

        detector_name = str(
            self.config.get("detector", "yolo_nano")
        ).lower()
        if detector_name not in {
            "yolo_nano",
            "tiny_object_detector",
            "tiny_multiscale",
        }:
            raise ValueError(
                f"Unsupported detector '{detector_name}'"
            )

        class_names = self.config.get("class_names", DEFAULT_CLASS_NAMES)
        width = int(self.config.get("model_width", 24))
        model, metadata = load_detector_checkpoint(
            str(checkpoint),
            class_names=class_names,
            width=width,
        )
        self.checkpoint_metadata = metadata
        self._move_model_to_runtime(model)
        model.eval()
        return model

    def preprocess(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Validate inputs and load the image tensor."""
        Draft7Validator(self.input_schema).validate(inputs)

        image_path = inputs["image"].strip()
        object_type = inputs["object_type"].strip()
        if not image_path:
            raise ValueError("image must not be empty")
        if not object_type:
            raise ValueError("object_type must not be empty")
        canonical_object_type = normalize_object_type(object_type)

        region = inputs.get("region")
        region_bbox = inputs.get("region_bbox")
        counting_mode = self._effective_counting_mode(inputs)
        if counting_mode == "regional" and (
            (not isinstance(region, str) or not region.strip())
            and region_bbox is None
        ):
            raise ValueError(
                "region or region_bbox is required when counting_mode='regional'"
            )
        if region_bbox is not None:
            if (
                not isinstance(region_bbox, (list, tuple))
                or len(region_bbox) != 4
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    for value in region_bbox
                )
            ):
                raise ValueError(
                    "region_bbox must contain four numeric coordinates"
                )
            coordinates = [float(value) for value in region_bbox]
            if not all(math.isfinite(value) for value in coordinates):
                raise ValueError("region_bbox coordinates must be finite")
            if not all(0.0 <= value <= 1.0 for value in coordinates):
                raise ValueError("region_bbox coordinates must be in [0, 1]")
            left, top, right, bottom = coordinates
            if right <= left or bottom <= top:
                raise ValueError("region_bbox must satisfy x2 > x1 and y2 > y1")

        input_size = parse_input_size(
            self.config.get("input_size", [640, 640])
        )
        original_size = inspect_oriented_image_size(image_path)
        strategy = self._inference_strategy(original_size)
        processed = {
            "image_path": image_path,
            "original_size": original_size,
            "input_size": input_size,
            "inference_strategy": strategy,
            "object_type": canonical_object_type,
            "normalized_object_type": canonical_object_type,
            "region": region.strip() if isinstance(region, str) else None,
            "region_bbox": (
                [float(value) for value in region_bbox]
                if region_bbox is not None
                else None
            ),
            "counting_mode": counting_mode,
        }
        if strategy == "tiled":
            processed["tile_windows"] = plan_tile_windows(
                original_size,
                tile_size=self._positive_int("tile_size", 1280),
                overlap=self._threshold("tile_overlap", 0.2),
                max_tiles=self._positive_int("max_tiles", 120),
                region_bbox=processed["region_bbox"],
            )
        else:
            processed["image"], _ = load_image_tensor(
                image_path,
                input_size,
            )
        return processed

    def infer(self, processed_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Run mock or production detector inference."""
        if isinstance(self.model, DeterministicMockDetector):
            return {
                "detections": self.model.predict(processed_inputs),
                "inference_strategy": "direct",
                "processed_tiles": 1,
            }
        if not isinstance(
            self.model,
            (TinyObjectDetector, MultiScaleObjectDetector),
        ):
            raise TypeError(
                "Loaded detector does not implement the expected model contract"
            )

        class_index = resolve_class_index(
            processed_inputs["object_type"],
            self.model.class_names,
        )
        if processed_inputs["inference_strategy"] == "tiled":
            detections: list[Dict[str, Any]] = []
            windows = processed_inputs["tile_windows"]
            for image, window in iter_tile_tensors(
                processed_inputs["image_path"],
                windows,
                processed_inputs["input_size"],
            ):
                tile_detections = self._infer_tensor(
                    image,
                    class_index,
                    processed_inputs["object_type"],
                )
                detections.extend(remap_tile_detections(
                    tile_detections,
                    window,
                    processed_inputs["original_size"],
                ))
            detections = non_max_suppression(
                detections,
                self._threshold("nms_iou_threshold", 0.5),
            )[:self._positive_int("max_detections", 300)]
            return {
                "detections": detections,
                "inference_strategy": "tiled",
                "processed_tiles": len(windows),
            }
        return {
            "detections": self._infer_tensor(
                processed_inputs["image"],
                class_index,
                processed_inputs["object_type"],
            ),
            "inference_strategy": "direct",
            "processed_tiles": 1,
        }

    def _infer_tensor(
        self,
        image_tensor: torch.Tensor,
        class_index: int,
        object_type: str,
    ) -> list[Dict[str, Any]]:
        """Run and decode the detector for one already-normalized image tensor."""
        image = image_tensor.to(self.device)
        if self._runtime_dtype() != torch.float32:
            image = image.to(dtype=self._runtime_dtype())

        with torch.inference_mode():
            raw_output = self.model(image)
        cpu_output = (
            {key: value.float().cpu() for key, value in raw_output.items()}
            if isinstance(raw_output, dict)
            else raw_output.float().cpu()
        )
        return decode_detector_outputs(
            cpu_output,
            class_index=class_index,
            min_confidence=self._confidence_threshold(
                object_type
            ),
            nms_iou_threshold=self._threshold(
                "nms_iou_threshold", 0.5
            ),
            max_detections=self._positive_int(
                "max_detections", 300
            ),
        )

    def postprocess(
        self,
        raw_outputs: Dict[str, Any],
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Filter detections and assemble the canonical output payload."""
        object_type = normalize_object_type(inputs["object_type"])
        detections = [
            validate_detection(detection)
            for detection in raw_outputs["detections"]
        ]
        min_confidence = self._confidence_threshold(object_type)
        detections = [
            detection
            for detection in detections
            if detection["confidence"] >= min_confidence
        ]
        detections = suppress_nested_detections(
            detections,
            containment_threshold=float(
                self.config.get("containment_threshold", 0.8)
            ),
        )

        counting_mode = self._effective_counting_mode(inputs)
        if counting_mode == "regional":
            if inputs.get("region_bbox") is not None:
                detections = filter_detections_by_bbox(
                    detections,
                    inputs["region_bbox"],
                )
            if inputs.get("region"):
                detections = filter_detections_by_region(
                    detections,
                    inputs["region"],
                )

        attribute_filters = inputs.get("attribute_filters") or {}
        color_filter_summary = None
        if "color" in attribute_filters:
            candidate_count = len(detections)
            scored = score_detections_by_color(
                detections,
                inputs["image"],
                attribute_filters["color"],
            )
            score_threshold = self._threshold("color_score_threshold", 0.35)
            detections = [
                detection
                for detection in scored
                if detection["color_confidence"] >= score_threshold
            ]
            color_filter_summary = {
                "requested_color": attribute_filters["color"],
                "candidate_count": candidate_count,
                "matched_count": len(detections),
                "score_threshold": score_threshold,
            }

        count = len(detections)
        aggregate_confidence = (
            sum(
                float(item.get("combined_confidence", item["confidence"]))
                for item in detections
            ) / count
            if count
            else 0.0
        )
        result = {
            "count": count,
            "object_type": object_type,
            "confidence": round(aggregate_confidence, 6),
            "counting_mode": counting_mode,
            "detection_details": detections,
            "applied_attribute_filters": dict(attribute_filters),
            "inference_strategy": raw_outputs["inference_strategy"],
            "processed_tiles": int(raw_outputs["processed_tiles"]),
            "annotated_image_base64": render_bounding_boxes_png_base64(
                inputs["image"],
                [item["bbox"] for item in detections],
                labels=[
                    f"{object_type} {index + 1}"
                    for index in range(len(detections))
                ],
            ),
        }
        if color_filter_summary is not None:
            result["color_filter_summary"] = color_filter_summary
        if inputs.get("region_bbox") is not None:
            result["applied_region_bbox"] = [
                float(value) for value in inputs["region_bbox"]
            ]
        return result

    @staticmethod
    def _effective_counting_mode(inputs: Dict[str, Any]) -> str:
        """Normalize an implicit bbox request and reject contradictory modes."""
        configured = inputs.get("counting_mode")
        if inputs.get("region_bbox") is not None:
            if configured is None:
                return "regional"
            if configured != "regional":
                raise ValueError(
                    "region_bbox requires counting_mode='regional' when mode is set"
                )
        return str(configured or "overall")

    def _inference_strategy(self, original_size: tuple[int, int]) -> str:
        """Select direct or tiled inference without exposing tiling to callers."""
        configured = str(self.config.get("inference_strategy", "auto")).lower()
        if configured not in {"auto", "direct", "tiled"}:
            raise ValueError(
                "inference_strategy must be 'auto', 'direct', or 'tiled'"
            )
        if isinstance(self.model, DeterministicMockDetector):
            return "direct"
        if configured != "auto":
            return configured
        threshold = self._positive_int("large_image_threshold", 2048)
        return "tiled" if max(original_size) > threshold else "direct"

    def _resolve_checkpoint_path(self) -> Path:
        configured = self.config.get(
            "checkpoint",
            self.weight_files["detector"],
        )
        path = Path(str(configured)).expanduser()
        if path.is_absolute():
            return path.resolve()
        if path.parts and path.parts[0] == "modules":
            return (PROJECT_ROOT / path).resolve()
        if path.parts and path.parts[0] == "weights":
            return (MODULE_ROOT / path).resolve()
        return (PROJECT_ROOT / path).resolve()

    def _move_model_to_runtime(self, model: torch.nn.Module) -> None:
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device requested but unavailable: {self.device}"
            )
        dtype = self._runtime_dtype()
        model.to(device=self.device, dtype=dtype)

    def _runtime_dtype(self) -> torch.dtype:
        precision = str(self.precision).lower()
        if precision == "fp32":
            return torch.float32
        if precision == "fp16":
            return torch.float16 if self.device.startswith("cuda") else torch.float32
        if precision == "bf16":
            return torch.bfloat16
        raise ValueError(
            "object_counting supports fp32, fp16, or bf16 precision"
        )

    def _threshold(self, key: str, default: float) -> float:
        value = float(self.config.get(key, default))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{key} must be in [0, 1]")
        return value

    def _confidence_threshold(self, object_type: str) -> float:
        """Resolve an optional per-class threshold with shared fallback."""
        thresholds = self.config.get("class_confidence_thresholds", {})
        if thresholds is None:
            thresholds = {}
        if not isinstance(thresholds, dict):
            raise ValueError("class_confidence_thresholds must be an object")
        normalized = normalize_object_type(object_type)
        value = thresholds.get(normalized, self.config.get("min_confidence", 0.3))
        threshold = float(value)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence threshold must be in [0, 1]")
        return threshold

    def _positive_int(self, key: str, default: int) -> int:
        value = int(self.config.get(key, default))
        if value <= 0:
            raise ValueError(f"{key} must be positive")
        return value
