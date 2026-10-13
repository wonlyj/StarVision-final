"""StarVision semantic-segmentation module."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import base64
import io

import numpy as np
import torch
from jsonschema import Draft7Validator
from PIL import Image, ImageOps

from modules.base_module import BaseModule
from modules.semantic_segmentation.src.data import (
    ISPRS_CLASS_NAMES,
    ISPRS_PALETTE,
    POTSDAM_LABEL_MAP_ID,
    image_to_tensor,
)
from modules.semantic_segmentation.src.model import load_segmentation_head
from shared.eo_encoder import get_shared_eo_encoder
from shared.qwen_eo_heads import (
    QwenSegmentationTokenHead,
    load_qwen_head_checkpoint,
)
from shared.vision_encoder import SharedVisionEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class _LazySegmentationModel:
    """Marker proving registration completed without loading task weights."""


class SemanticSegmentationModule(BaseModule):
    """Produce original-resolution six-class semantic masks."""
    module_name = "semantic_segmentation"
    description = "对遥感图像逐像素分类，输出与原图同尺寸的无损类别索引掩膜及类别占比"
    version = "0.2.0"
    input_schema = {
        "type": "object",
        "required": ["image"],
        "properties": {"image": {"type": "string", "minLength": 1, "description": "遥感图像路径"}},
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
            "mask_png_base64": {"type": "string"},
            "preview_png_base64": {"type": "string"},
            "overlay_png_base64": {"type": "string"},
            "mask_width": {"type": "integer", "minimum": 1},
            "mask_height": {"type": "integer", "minimum": 1},
            "classes": {"type": "array", "items": {"type": "object", "required": ["class_id", "label", "pixel_count", "ratio"], "properties": {"class_id": {"type": "integer"}, "label": {"type": "string"}, "pixel_count": {"type": "integer"}, "ratio": {"type": "number"}}}},
            "label_map_id": {"type": "string"},
            "error": {"type": "string"},
            "error_type": {"type": "string"},
        },
        "allOf": [{
            "if": {"properties": {"status": {"const": "success"}}},
            "then": {"required": ["mask_png_base64", "preview_png_base64", "overlay_png_base64", "mask_width", "mask_height", "classes", "label_map_id"]},
            "else": {"required": ["error", "error_type"]},
        }],
    }
    supported_datasets = ["ISPRS Potsdam"]
    weight_files = {
        "encoder": "modules/semantic_segmentation/weights/eo_encoder.pth",
        "head": "modules/semantic_segmentation/weights/segmenter_head.pth",
        "qwen_head": "modules/semantic_segmentation/weights/qwen_segmenter_head.pth",
    }

    def _load_model(self) -> Any:
        """Create a lightweight marker; task weights load on first inference."""
        self.mock_mode = bool(self.config.get("mock_mode", False))
        self.backend = str(self.config.get("backend", "shared_eo")).lower()
        if self.backend not in {"shared_eo", "qwen_tokens"}:
            raise ValueError("semantic_segmentation backend must be shared_eo or qwen_tokens")
        self.class_names = list(ISPRS_CLASS_NAMES)
        self.label_map_id = POTSDAM_LABEL_MAP_ID if not self.mock_mode else "segmentation-mock-v1"
        return _LazySegmentationModel()

    def _ensure_model_loaded(self) -> None:
        """Load and validate the shared encoder plus segmentation head once."""
        if self.mock_mode or not isinstance(self.model, _LazySegmentationModel):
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
            head, metadata = load_qwen_head_checkpoint(
                head_path,
                task="segmentation",
            )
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
        encoder, _ = get_shared_eo_encoder(
            encoder_path,
            device=self.device,
            dtype=self._runtime_dtype(),
        )
        model, metadata = load_segmentation_head(head_path, encoder, encoder_path)
        if model.num_classes != len(self.class_names):
            raise ValueError("Segmentation checkpoint class count does not match the Potsdam label map")
        self.label_map_id = str(metadata.get("label_map_id", POTSDAM_LABEL_MAP_ID))
        model.to(device=self.device, dtype=self._runtime_dtype()).eval()
        self.model = model

    def preprocess(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Validate and decode an image without resizing away its boundaries."""
        Draft7Validator(self.input_schema).validate(inputs)
        path = Path(inputs["image"]).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        processed: dict[str, Any] = {
            "image_path": str(path.resolve()),
            "size": image.size,
        }
        if self.backend == "shared_eo" or self.mock_mode:
            processed["image"] = image_to_tensor(image).unsqueeze(0)
        return processed

    def infer(self, processed_inputs: dict[str, Any]) -> torch.Tensor:
        """Run mock segmentation or tiled production inference."""
        if self.mock_mode:
            image = processed_inputs["image"]
            height, width = image.shape[-2:]
            rows = torch.arange(height).view(height, 1)
            cols = torch.arange(width).view(1, width)
            return ((rows // 16 + cols // 16) % len(self.class_names)).to(torch.uint8)
        self._ensure_model_loaded()
        if self.backend == "qwen_tokens":
            encoded = self.qwen_encoder.encode(processed_inputs["image_path"])
            if not isinstance(self.model, QwenSegmentationTokenHead):
                raise TypeError("Loaded Route-A segmentation head has the wrong type")
            width, height = processed_inputs["size"]
            with torch.inference_mode():
                logits = self.model(
                    encoded["features"],
                    tuple(encoded["grid_size"]),
                    (height, width),
                )
            return logits[0].argmax(dim=0).to(torch.uint8).cpu()
        image = processed_inputs["image"]
        return self._predict_tiled(image)

    def _predict_tiled(self, image: torch.Tensor) -> torch.Tensor:
        """Blend overlapping tile logits and return one class per input pixel."""
        _, _, height, width = image.shape
        tile_size = int(self.config.get("tile_size", 512))
        stride = int(self.config.get("tile_stride", max(tile_size * 3 // 4, 1)))
        if tile_size <= 0 or stride <= 0 or stride > tile_size:
            raise ValueError("tile_size must be positive and tile_stride must be in (0, tile_size]")
        ys = self._tile_starts(height, tile_size, stride)
        xs = self._tile_starts(width, tile_size, stride)
        scores = torch.zeros((len(self.class_names), height, width), dtype=torch.float32)
        weights = torch.zeros((height, width), dtype=torch.float32)
        for y in ys:
            for x in xs:
                patch = image[:, :, y:min(y + tile_size, height), x:min(x + tile_size, width)]
                patch = patch.to(device=self.device, dtype=self._runtime_dtype())
                with torch.inference_mode():
                    logits = self.model(patch)[0].float().cpu()
                ph, pw = logits.shape[-2:]
                blend = self._blend_weights(ph, pw)
                scores[:, y:y + ph, x:x + pw] += logits * blend
                weights[y:y + ph, x:x + pw] += blend
        return (scores / weights.clamp_min(1e-6)).argmax(dim=0).to(torch.uint8)

    @staticmethod
    def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
        """Return unique starts covering both image borders."""
        if length <= tile_size:
            return [0]
        starts = list(range(0, length - tile_size + 1, stride))
        if starts[-1] != length - tile_size:
            starts.append(length - tile_size)
        return starts

    @staticmethod
    def _blend_weights(height: int, width: int) -> torch.Tensor:
        """Create nonzero separable Hann weights for overlap blending."""
        if height < 3 or width < 3:
            return torch.ones((height, width), dtype=torch.float32)
        y = torch.hann_window(height, periodic=False).clamp_min(0.05)
        x = torch.hann_window(width, periodic=False).clamp_min(0.05)
        return y[:, None] * x[None, :]

    def postprocess(self, raw_outputs: torch.Tensor, inputs: dict[str, Any]) -> dict[str, Any]:
        """Encode a lossless class-index PNG and class-area summary."""
        mask = raw_outputs.detach().cpu().numpy().astype(np.uint8)
        image = Image.fromarray(mask, mode="L")
        palette = np.asarray(ISPRS_PALETTE, dtype=np.uint8)
        preview = Image.fromarray(palette[mask], mode="RGB")
        with Image.open(inputs["image"]) as source:
            original = ImageOps.exif_transpose(source).convert("RGB")
        if original.size != preview.size:
            raise ValueError("Segmentation mask size does not match the input image")
        overlay = Image.blend(original, preview, 0.45)
        total = int(mask.size)
        classes = []
        for class_id, label in enumerate(self.class_names):
            count = int(np.count_nonzero(mask == class_id))
            classes.append({
                "class_id": class_id,
                "label": label,
                "pixel_count": count,
                "ratio": round(count / total, 8),
            })
        return {
            "mask_png_base64": self._encode_png(image),
            "preview_png_base64": self._encode_png(preview),
            "overlay_png_base64": self._encode_png(overlay),
            "mask_width": image.width,
            "mask_height": image.height,
            "classes": classes,
            "label_map_id": self.label_map_id,
        }

    @staticmethod
    def _encode_png(image: Image.Image) -> str:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def _resolve_path(self, value: Any) -> Path:
        """Resolve a project-relative deployment artifact path."""
        path = Path(str(value)).expanduser()
        return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    def _runtime_dtype(self) -> torch.dtype:
        """Map the configured precision to a supported torch dtype."""
        precision = str(self.precision).lower()
        if precision == "fp32" or not self.device.startswith("cuda"):
            return torch.float32
        if precision == "fp16":
            return torch.float16
        if precision == "bf16":
            return torch.bfloat16
        raise ValueError("semantic_segmentation supports fp32, fp16, or bf16")
