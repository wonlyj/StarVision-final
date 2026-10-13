"""Visual grounding task module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch
from jsonschema import Draft7Validator

from modules.base_module import BaseModule
from shared.referring_expressions import normalize_referring_expression
from shared.visualization import render_bounding_boxes_png_base64
from modules.visual_grounding.src.model import (
    DeterministicMockGrounder,
    GroundingHead,
    decode_grounding_output,
    encode_text_tokens,
    grounding_model_config,
    load_grounding_checkpoint,
)
from modules.visual_grounding.src.utils import (
    extract_visual_features,
    inspect_image,
    normalize_bbox,
)
from shared.vision_encoder import SharedVisionEncoder


MODULE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class VisualGroundingModule(BaseModule):
    """Locate the object described by a referring expression."""

    module_name = "visual_grounding"
    description = "根据自然语言指代描述，在遥感图像中定位目标并返回归一化边界框"
    version = "0.3.0"

    input_schema = {
        "type": "object",
        "required": ["image", "referring_expression"],
        "properties": {
            "image": {"type": "string", "description": "遥感图像路径"},
            "referring_expression": {
                "type": "string",
                "description": (
                    "目标指代文本，如 'The tennis court on the left side "
                    "of the image'"
                ),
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
            "bbox",
        ],
        "properties": {
            "status": {"type": "string", "enum": ["success", "error"]},
            "module": {"type": "string"},
            "module_version": {"type": "string"},
            "inference_time_ms": {"type": "number"},
            "bbox": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": "[x1, y1, x2, y2]，归一化到 [0, 1]",
            },
            "bbox_type": {
                "type": "string",
                "enum": ["horizontal", "oriented"],
                "default": "horizontal",
            },
            "angle": {
                "type": "number",
                "description": "旋转角度（仅 oriented 模式）",
            },
            "iou_confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "is_unique_target": {
                "type": "boolean",
                "description": "目标在其类别中是否唯一",
            },
            "referring_expression": {"type": "string"},
            "annotated_image_base64": {"type": "string"},
            "error": {"type": "string"},
            "error_type": {"type": "string"},
        },
        "allOf": [{
            "if": {"properties": {"status": {"const": "success"}}},
            "then": {
                "required": [
                    "referring_expression",
                    "annotated_image_base64",
                ]
            },
        }],
    }

    supported_datasets = ["VRSBench"]
    weight_files = {"grounding_head": "weights/grounding_head.pth"}

    def _load_model(self) -> Any:
        """Load the mock grounder or production head and shared encoder."""
        if bool(self.config.get("mock_mode", False)):
            self.vision_encoder = None
            return DeterministicMockGrounder()

        checkpoint = self._resolve_checkpoint_path()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                "Visual-grounding checkpoint not found: "
                f"{checkpoint}. Set mock_mode=true only for interface tests."
            )

        model, metadata = load_grounding_checkpoint(
            str(checkpoint),
            default_config=self._model_config(),
        )
        self.checkpoint_metadata = metadata
        vocabulary = metadata.get("text_vocabulary")
        self.text_vocabulary = (
            dict(vocabulary) if isinstance(vocabulary, dict) else None
        )
        self._move_model_to_runtime(model)
        model.eval()

        encoder_config = self.config.get("vision_encoder", {})
        if not isinstance(encoder_config, dict):
            raise ValueError("vision_encoder config must be an object")
        self.vision_encoder = SharedVisionEncoder(dict(encoder_config))
        return model

    def preprocess(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Validate the image and referring expression."""
        Draft7Validator(self.input_schema).validate(inputs)
        image_path = inputs["image"].strip()
        expression = inputs["referring_expression"].strip()
        if not image_path:
            raise ValueError("image must not be empty")
        if not expression:
            raise ValueError("referring_expression must not be empty")

        original_size = inspect_image(image_path)
        model_config = self._active_model_config()
        model_expression = normalize_referring_expression(expression)
        token_ids = encode_text_tokens(
            model_expression,
            vocabulary_size=model_config["text_vocabulary_size"],
            max_tokens=model_config["max_text_tokens"],
            vocabulary=getattr(self, "text_vocabulary", None),
        )
        return {
            "image_path": image_path,
            "original_size": original_size,
            "referring_expression": model_expression,
            "text_token_ids": token_ids,
        }

    def infer(self, processed_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Run mock inference or shared-encoder plus Grounding Head inference."""
        if isinstance(self.model, DeterministicMockGrounder):
            return self.model.predict(processed_inputs)
        if not isinstance(self.model, GroundingHead):
            raise TypeError(
                "Loaded grounding model does not implement GroundingHead"
            )
        if self.vision_encoder is None:
            raise RuntimeError("Shared vision encoder is unavailable")

        encoded = self.vision_encoder.encode(
            processed_inputs["image_path"]
        )
        visual_features = extract_visual_features(encoded).to(self.device)
        grid_size = encoded.get("grid_size")
        if (
            not isinstance(grid_size, (tuple, list))
            or len(grid_size) != 2
        ):
            raise ValueError(
                "Shared vision encoder output has invalid grid_size"
            )
        text_token_ids = processed_inputs["text_token_ids"].to(self.device)
        dtype = self._runtime_dtype()
        if dtype != torch.float32:
            visual_features = visual_features.to(dtype=dtype)

        with torch.inference_mode():
            raw_outputs = self.model(
                visual_features,
                text_token_ids,
                grid_sizes=[grid_size],
            )
        return decode_grounding_output({
            key: value.float().cpu()
            for key, value in raw_outputs.items()
        })

    def postprocess(
        self,
        raw_outputs: Dict[str, Any],
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Normalize geometric outputs and assemble the canonical payload."""
        bbox = normalize_bbox(raw_outputs["bbox"])
        confidence = min(
            1.0,
            max(0.0, float(raw_outputs.get("iou_confidence", 0.0))),
        )
        bbox_type = str(
            self.config.get("bbox_type", "horizontal")
        ).lower()
        if bbox_type not in {"horizontal", "oriented"}:
            raise ValueError(
                "bbox_type must be 'horizontal' or 'oriented'"
            )

        result: Dict[str, Any] = {
            "bbox": bbox,
            "bbox_type": bbox_type,
            "iou_confidence": round(confidence, 6),
            "is_unique_target": bool(
                raw_outputs.get("is_unique_target", False)
            ),
            "referring_expression": inputs["referring_expression"],
            "annotated_image_base64": render_bounding_boxes_png_base64(
                inputs["image"],
                [bbox],
                labels=["target"],
                angles=(
                    [float(raw_outputs.get("angle", 0.0))]
                    if bbox_type == "oriented"
                    else None
                ),
            ),
        }
        if bbox_type == "oriented":
            result["angle"] = float(raw_outputs.get("angle", 0.0))
        return result

    def _resolve_checkpoint_path(self) -> Path:
        configured = self.config.get(
            "checkpoint",
            self.weight_files["grounding_head"],
        )
        path = Path(str(configured)).expanduser()
        if path.is_absolute():
            return path.resolve()
        if path.parts and path.parts[0] == "modules":
            return (PROJECT_ROOT / path).resolve()
        return (MODULE_ROOT / path).resolve()

    def _model_config(self) -> Dict[str, Any]:
        return grounding_model_config(self.config)

    def _active_model_config(self) -> Dict[str, int]:
        if isinstance(self.model, GroundingHead):
            return {
                "text_vocabulary_size": self.model.text_vocabulary_size,
                "max_text_tokens": self.model.max_text_tokens,
            }
        configured = self._model_config()
        return {
            "text_vocabulary_size": configured["text_vocabulary_size"],
            "max_text_tokens": configured["max_text_tokens"],
        }

    def _move_model_to_runtime(self, model: GroundingHead) -> None:
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device requested but unavailable: {self.device}"
            )
        model.to(device=self.device, dtype=self._runtime_dtype())

    def _runtime_dtype(self) -> torch.dtype:
        precision = str(self.precision).lower()
        if precision == "fp32":
            return torch.float32
        if precision == "fp16":
            return (
                torch.float16
                if self.device.startswith("cuda")
                else torch.float32
            )
        if precision == "bf16":
            return torch.bfloat16
        raise ValueError(
            "visual_grounding supports fp32, fp16, or bf16 precision"
        )
