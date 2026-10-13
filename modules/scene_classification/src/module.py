"""StarVision scene-classification module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from jsonschema import Draft7Validator
from PIL import Image, ImageOps

from modules.base_module import BaseModule
from modules.scene_classification.src.data import NWPU_CLASS_NAMES, image_to_tensor
from modules.scene_classification.src.model import load_scene_head
from shared.eo_encoder import get_shared_eo_encoder
from shared.qwen_eo_heads import (
    QwenSceneTokenHead,
    load_qwen_head_checkpoint,
)
from shared.vision_encoder import SharedVisionEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MOCK_CLASSES = ("airport", "forest", "harbor", "residential_area", "river")


class _LazySceneModel:
    """Marker proving registration completed without loading task weights."""


class SceneClassificationModule(BaseModule):
    """Classify the dominant remote-sensing scene in one image."""
    module_name = "scene_classification"
    description = "识别单幅遥感图像的整体场景类别，并返回可复现的 Top-K 置信度"
    version = "0.1.0"
    input_schema = {
        "type": "object",
        "required": ["image"],
        "properties": {
            "image": {"type": "string", "minLength": 1, "description": "遥感图像路径"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 1},
        },
        "additionalProperties": False,
    }
    output_schema = {
        "type": "object",
        "required": ["status", "module", "module_version", "inference_time_ms"],
        "properties": {
            "status": {"type": "string", "enum": ["success", "error"]},
            "module": {"type": "string"},
            "module_version": {"type": "string"},
            "inference_time_ms": {"type": "number"},
            "label": {"type": "string"},
            "label_index": {"type": "integer", "minimum": 0},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "top_k": {"type": "array", "minItems": 1, "items": {"type": "object", "required": ["label", "label_index", "confidence"], "properties": {"label": {"type": "string"}, "label_index": {"type": "integer"}, "confidence": {"type": "number"}}}},
            "label_map_id": {"type": "string"},
            "error": {"type": "string"},
            "error_type": {"type": "string"},
        },
        "allOf": [{
            "if": {"properties": {"status": {"const": "success"}}},
            "then": {"required": ["label", "label_index", "confidence", "top_k", "label_map_id"]},
            "else": {"required": ["error", "error_type"]},
        }],
    }
    supported_datasets = ["NWPU-RESISC45"]
    weight_files = {
        "encoder": "modules/scene_classification/weights/eo_encoder.pth",
        "head": "modules/scene_classification/weights/scene_classifier.pth",
        "qwen_head": "modules/scene_classification/weights/qwen_scene_head.pth",
    }

    def _load_model(self) -> Any:
        """Create a lightweight marker; task weights load on first inference."""
        self.mock_mode = bool(self.config.get("mock_mode", False))
        self.backend = str(self.config.get("backend", "shared_eo")).lower()
        if self.backend not in {"shared_eo", "qwen_tokens"}:
            raise ValueError("scene_classification backend must be shared_eo or qwen_tokens")
        if self.mock_mode:
            self.class_names = list(MOCK_CLASSES)
            self.label_map_id = "scene-mock-v1"
        else:
            self.class_names = list(self.config.get("class_names", NWPU_CLASS_NAMES))
            self.label_map_id = "nwpu-resisc45-v1"
        return _LazySceneModel()

    def _ensure_model_loaded(self) -> None:
        """Load and validate the shared encoder plus classification head once."""
        if self.mock_mode or not isinstance(self.model, _LazySceneModel):
            return
        if self.backend == "qwen_tokens":
            vision_config = dict(self.config.get("vision_encoder", {}))
            shared_mllm = self.config.get("shared_mllm")
            if shared_mllm is not None:
                vision_config["shared_mllm"] = dict(shared_mllm)
            self.qwen_encoder = SharedVisionEncoder(vision_config)
            head_path = self._resolve_path(
                self.config.get("qwen_checkpoint", self.weight_files["qwen_head"])
            )
            head, metadata = load_qwen_head_checkpoint(head_path, task="scene")
            self.class_names = list(metadata["class_names"])
            self.label_map_id = str(metadata["label_map_id"])
            head.to(device=self.device, dtype=self._runtime_dtype()).eval()
            self.model = head
            return
        encoder_path = self._resolve_path(
            self.config.get("encoder_checkpoint", self.weight_files["encoder"])
        )
        head_path = self._resolve_path(
            self.config.get("checkpoint", self.weight_files["head"])
        )
        dtype = self._runtime_dtype()
        encoder, _ = get_shared_eo_encoder(encoder_path, device=self.device, dtype=dtype)
        model, metadata = load_scene_head(head_path, encoder, encoder_path)
        self.class_names = list(metadata["class_names"])
        self.label_map_id = str(metadata.get("label_map_id", "nwpu-resisc45-v1"))
        model.to(device=self.device, dtype=dtype).eval()
        self.model = model

    def preprocess(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Validate one image and create its normalized RGB tensor."""
        Draft7Validator(self.input_schema).validate(inputs)
        path = Path(inputs["image"]).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        size = self.config.get("input_size", [256, 256])
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise ValueError("input_size must contain height and width")
        processed: dict[str, Any] = {
            "image_path": str(path.resolve()),
            "top_k": min(int(inputs.get("top_k", 1)), len(self.class_names)),
        }
        if self.backend == "shared_eo" or self.mock_mode:
            processed["image"] = image_to_tensor(
                image,
                (int(size[0]), int(size[1])),
            ).unsqueeze(0)
        return processed

    def infer(self, processed_inputs: dict[str, Any]) -> torch.Tensor:
        """Run deterministic mock logits or the lazily loaded production model."""
        if self.mock_mode:
            values = torch.arange(len(self.class_names), 0, -1, dtype=torch.float32)
            return values.unsqueeze(0)
        self._ensure_model_loaded()
        if self.backend == "qwen_tokens":
            encoded = self.qwen_encoder.encode(processed_inputs["image_path"])
            if not isinstance(self.model, QwenSceneTokenHead):
                raise TypeError("Loaded Route-A scene head has the wrong type")
            with torch.inference_mode():
                return self.model(encoded["features"]).float().cpu()
        image = processed_inputs["image"].to(device=self.device, dtype=self._runtime_dtype())
        with torch.inference_mode():
            return self.model(image).float().cpu()

    def postprocess(self, raw_outputs: torch.Tensor, inputs: dict[str, Any]) -> dict[str, Any]:
        """Convert logits to a versioned Top-K scene prediction."""
        probabilities = torch.softmax(raw_outputs[0], dim=0)
        requested = min(int(inputs.get("top_k", 1)), len(self.class_names))
        scores, indices = probabilities.topk(requested)
        top_k = [
            {"label": self.class_names[int(index)], "label_index": int(index), "confidence": round(float(score), 8)}
            for score, index in zip(scores, indices)
        ]
        return {
            "label": top_k[0]["label"],
            "label_index": top_k[0]["label_index"],
            "confidence": top_k[0]["confidence"],
            "top_k": top_k,
            "label_map_id": self.label_map_id,
        }

    def _resolve_path(self, value: Any) -> Path:
        """Resolve a project-relative deployment artifact path."""
        path = Path(str(value)).expanduser()
        if path.is_absolute():
            return path.resolve()
        return (PROJECT_ROOT / path).resolve()

    def _runtime_dtype(self) -> torch.dtype:
        """Map the configured precision to a supported torch dtype."""
        precision = str(self.precision).lower()
        if precision == "fp32" or not self.device.startswith("cuda"):
            return torch.float32
        if precision == "fp16":
            return torch.float16
        if precision == "bf16":
            return torch.bfloat16
        raise ValueError("scene_classification supports fp32, fp16, or bf16")
