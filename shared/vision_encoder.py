"""Shared visual feature extraction backed by the process-wide MLLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional
import logging

import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from shared.mllm_runtime import (
    SharedMLLMRuntime,
    get_shared_mllm_runtime,
)


logger = logging.getLogger(__name__)


class VisionEncoderError(RuntimeError):
    """Raised when shared visual feature extraction cannot complete."""


class SharedVisionEncoder:
    """
    Extract spatial image tokens from the process-wide Qwen2-VL base model.

    The encoder never loads a second model. It opens a base-model session on
    ``SharedMLLMRuntime`` so task LoRA adapters cannot affect visual features.
    """

    def __init__(self, config: Optional[Mapping[str, Any]] = None):
        self.config = dict(config or {})
        encoder_type = str(
            self.config.get("type", "shared_mllm")
        ).lower()
        if encoder_type != "shared_mllm":
            raise VisionEncoderError(
                f"Unsupported shared vision encoder type '{encoder_type}'"
            )

        shared_config = self.config.get("shared_mllm")
        if not isinstance(shared_config, Mapping):
            raise VisionEncoderError(
                "vision_encoder.shared_mllm configuration is required"
            )

        self.output_dim = self._optional_positive_int(
            self.config.get(
                "output_dim",
                self.config.get("feature_dim"),
            ),
            "vision_encoder.output_dim",
        )
        self.projection = str(
            self.config.get("projection", "adaptive_avg_pool")
        ).lower()
        if self.projection not in {"adaptive_avg_pool", "identity"}:
            raise VisionEncoderError(
                "vision_encoder.projection must be "
                "'adaptive_avg_pool' or 'identity'"
            )

        self.runtime: SharedMLLMRuntime = get_shared_mllm_runtime(
            {"shared_mllm": dict(shared_config)}
        )
        logger.info(
            "[SharedVisionEncoder] Initialized with shared MLLM runtime"
        )

    def encode(self, image_path: str) -> Dict[str, Any]:
        """
        Encode one image into spatial visual tokens.

        Returns:
            A dictionary containing ``features`` with shape
            ``[num_visual_tokens, feature_dim]``, the post-merge
            ``grid_size``, and ``original_size`` in ``(width, height)`` order.
        """
        path = Path(image_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError) as error:
            raise VisionEncoderError(
                f"Cannot read image '{path}': {error}"
            ) from error

        original_size = image.size
        with self.runtime.session() as session:
            processor = session.processor
            model = self._feature_model(session.model)
            try:
                processed = processor(
                    images=image,
                    return_tensors="pt",
                )
            except Exception as error:
                raise VisionEncoderError(
                    f"MLLM image preprocessing failed: {error}"
                ) from error

            pixel_values = processed.get("pixel_values")
            image_grid_thw = processed.get("image_grid_thw")
            if pixel_values is None or image_grid_thw is None:
                raise VisionEncoderError(
                    "MLLM processor did not return pixel_values and "
                    "image_grid_thw"
                )

            device = self._visual_device(model)
            pixel_values = pixel_values.to(device)
            image_grid_thw = image_grid_thw.to(device)
            try:
                with torch.inference_mode():
                    outputs = model.get_image_features(
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                    )
            except Exception as error:
                raise VisionEncoderError(
                    f"MLLM visual encoder failed: {error}"
                ) from error

            features = self._extract_single_image_features(outputs)
            source_feature_dim = int(features.shape[-1])
            features = self._project_features(features)
            grid_size = self._grid_size(
                image_grid_thw,
                model,
                processor,
            )

        return {
            "features": features.detach(),
            "grid_size": grid_size,
            "original_size": original_size,
            "feature_dim": int(features.shape[-1]),
            "source_feature_dim": source_feature_dim,
        }

    def encode_pair(
        self,
        image_t1: str,
        image_t2: str,
    ) -> Dict[str, Any]:
        """Encode an aligned image pair and return token-wise differences."""
        encoded_t1 = self.encode(image_t1)
        encoded_t2 = self.encode(image_t2)
        features_t1 = encoded_t1["features"]
        features_t2 = encoded_t2["features"]
        if features_t1.shape != features_t2.shape:
            raise VisionEncoderError(
                "Paired images produced different feature shapes: "
                f"{tuple(features_t1.shape)} and "
                f"{tuple(features_t2.shape)}"
            )
        return {
            "features_t1": features_t1,
            "features_t2": features_t2,
            "diff_features": features_t2 - features_t1,
            "grid_size": encoded_t1["grid_size"],
            "original_size_t1": encoded_t1["original_size"],
            "original_size_t2": encoded_t2["original_size"],
            "feature_dim": encoded_t1["feature_dim"],
        }

    @staticmethod
    def _feature_model(model: Any) -> Any:
        if callable(getattr(model, "get_image_features", None)):
            return model
        get_base_model = getattr(model, "get_base_model", None)
        if callable(get_base_model):
            base_model = get_base_model()
            if callable(
                getattr(base_model, "get_image_features", None)
            ):
                return base_model
        raise VisionEncoderError(
            "Shared MLLM does not expose get_image_features()"
        )

    @staticmethod
    def _visual_device(model: Any) -> torch.device:
        visual = getattr(
            getattr(model, "model", None),
            "visual",
            getattr(model, "visual", None),
        )
        if visual is not None:
            parameter = next(visual.parameters(), None)
            if parameter is not None:
                return parameter.device
        parameter = next(model.parameters(), None)
        if parameter is None:
            raise VisionEncoderError(
                "Cannot determine shared MLLM visual device"
            )
        return parameter.device

    @staticmethod
    def _extract_single_image_features(outputs: Any) -> torch.Tensor:
        features = getattr(outputs, "pooler_output", None)
        if features is None and isinstance(outputs, Mapping):
            features = outputs.get("pooler_output")
        if features is None and isinstance(outputs, (tuple, list)):
            features = outputs
        if isinstance(features, (tuple, list)):
            if len(features) != 1:
                raise VisionEncoderError(
                    "Expected visual features for exactly one image"
                )
            features = features[0]
        if not isinstance(features, torch.Tensor):
            raise VisionEncoderError(
                "MLLM visual encoder returned no tensor features"
            )
        if features.ndim == 3 and features.shape[0] == 1:
            features = features.squeeze(0)
        if features.ndim != 2:
            raise VisionEncoderError(
                "Expected visual features with shape [tokens, dim], got "
                f"{tuple(features.shape)}"
            )
        return features

    def _project_features(
        self,
        features: torch.Tensor,
    ) -> torch.Tensor:
        source_dim = int(features.shape[-1])
        if self.output_dim is None or self.output_dim == source_dim:
            return features
        if self.projection == "identity":
            raise VisionEncoderError(
                "identity projection requires output_dim to equal the "
                f"MLLM feature dimension ({source_dim})"
            )
        if self.output_dim > source_dim:
            raise VisionEncoderError(
                "vision_encoder.output_dim cannot exceed the MLLM feature "
                f"dimension ({source_dim})"
            )
        pooled = F.adaptive_avg_pool1d(
            features.float().unsqueeze(0),
            self.output_dim,
        ).squeeze(0)
        return pooled.to(dtype=features.dtype)

    @staticmethod
    def _grid_size(
        image_grid_thw: torch.Tensor,
        model: Any,
        processor: Any,
    ) -> tuple[int, int]:
        grid = image_grid_thw.detach().cpu()
        if grid.shape != (1, 3):
            raise VisionEncoderError(
                "Expected image_grid_thw with shape [1, 3], got "
                f"{tuple(grid.shape)}"
            )
        merge_size = getattr(
            getattr(
                getattr(model, "model", None),
                "visual",
                getattr(model, "visual", None),
            ),
            "spatial_merge_size",
            None,
        )
        if merge_size is None:
            merge_size = getattr(
                getattr(processor, "image_processor", None),
                "merge_size",
                1,
            )
        merge_size = int(merge_size)
        if merge_size <= 0:
            raise VisionEncoderError(
                "MLLM spatial merge size must be positive"
            )
        height = int(grid[0, 1].item())
        width = int(grid[0, 2].item())
        if height % merge_size or width % merge_size:
            raise VisionEncoderError(
                "Image token grid is not divisible by spatial merge size"
            )
        return height // merge_size, width // merge_size

    @staticmethod
    def _optional_positive_int(
        value: Any,
        name: str,
    ) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, bool):
            raise VisionEncoderError(f"{name} must be a positive integer")
        try:
            parsed = int(value)
        except (TypeError, ValueError) as error:
            raise VisionEncoderError(
                f"{name} must be a positive integer"
            ) from error
        if parsed <= 0:
            raise VisionEncoderError(
                f"{name} must be a positive integer"
            )
        return parsed
