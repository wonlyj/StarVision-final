"""Lightweight detector definitions for the object-counting module."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import nn


DEFAULT_CLASS_NAMES = (
    "vehicle",
    "ship",
    "airplane",
    "building",
    "tennis-court",
    "harbor",
    "bridge",
    "storage-tank",
    "baseball-diamond",
    "windmill",
    "ground-track-field",
    "overpass",
    "basketball-court",
    "swimming-pool",
    "stadium",
    "expressway-service-area",
    "trainstation",
    "roundabout",
    "airport",
    "expressway-toll-station",
    "chimney",
    "soccer-ball-field",
    "dam",
    "golffield",
    "helicopter",
    "container-crane",
    "helipad",
)


class ConvBlock(nn.Sequential):
    """Convolution, batch normalization, and SiLU activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class TinyObjectDetector(nn.Module):
    """
    Compact YOLO-style detector used by the production inference skeleton.

    A checkpoint must be supplied before this model is used in production.
    Randomly initialized weights are never used as a silent fallback.
    """

    def __init__(
        self,
        class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
        *,
        width: int = 24,
    ) -> None:
        super().__init__()
        if not class_names:
            raise ValueError("class_names must not be empty")
        if width <= 0:
            raise ValueError("width must be positive")

        self.class_names = tuple(str(name) for name in class_names)
        channels = (width, width * 2, width * 4, width * 6)
        self.backbone = nn.Sequential(
            ConvBlock(3, channels[0], stride=2),
            ConvBlock(channels[0], channels[0]),
            ConvBlock(channels[0], channels[1], stride=2),
            ConvBlock(channels[1], channels[1]),
            ConvBlock(channels[1], channels[2], stride=2),
            ConvBlock(channels[2], channels[2]),
            ConvBlock(channels[2], channels[3], stride=2),
            ConvBlock(channels[3], channels[3]),
        )
        self.prediction_head = nn.Conv2d(
            channels[3],
            5 + len(self.class_names),
            kernel_size=1,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return raw box, objectness, and class logits."""
        return self.prediction_head(self.backbone(images))


class MultiScaleObjectDetector(nn.Module):
    """Lightweight FPN detector with stride 8, 16, and 32 predictions."""

    def __init__(
        self,
        class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
        *,
        width: int = 24,
    ) -> None:
        super().__init__()
        if not class_names:
            raise ValueError("class_names must not be empty")
        if width <= 0:
            raise ValueError("width must be positive")

        self.class_names = tuple(str(name) for name in class_names)
        c1, c2, c3, c4, c5 = (
            width,
            width * 2,
            width * 4,
            width * 6,
            width * 8,
        )
        neck_channels = width * 4
        output_channels = 5 + len(self.class_names)
        self.stem = ConvBlock(3, c1, stride=2)
        self.stage2 = nn.Sequential(
            ConvBlock(c1, c2, stride=2),
            ConvBlock(c2, c2),
        )
        self.stage3 = nn.Sequential(
            ConvBlock(c2, c3, stride=2),
            ConvBlock(c3, c3),
        )
        self.stage4 = nn.Sequential(
            ConvBlock(c3, c4, stride=2),
            ConvBlock(c4, c4),
        )
        self.stage5 = nn.Sequential(
            ConvBlock(c4, c5, stride=2),
            ConvBlock(c5, c5),
        )
        self.lateral3 = nn.Conv2d(c3, neck_channels, kernel_size=1)
        self.lateral4 = nn.Conv2d(c4, neck_channels, kernel_size=1)
        self.lateral5 = nn.Conv2d(c5, neck_channels, kernel_size=1)
        self.smooth3 = ConvBlock(neck_channels, neck_channels)
        self.smooth4 = ConvBlock(neck_channels, neck_channels)
        self.smooth5 = ConvBlock(neck_channels, neck_channels)
        self.head3 = nn.Conv2d(neck_channels, output_channels, kernel_size=1)
        self.head4 = nn.Conv2d(neck_channels, output_channels, kernel_size=1)
        self.head5 = nn.Conv2d(neck_channels, output_channels, kernel_size=1)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return stride 8, 16, and 32 raw detector predictions."""
        x1 = self.stem(images)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)
        x5 = self.stage5(x4)

        p5 = self.lateral5(x5)
        p4 = self.lateral4(x4) + F.interpolate(
            p5,
            size=x4.shape[-2:],
            mode="nearest",
        )
        p3 = self.lateral3(x3) + F.interpolate(
            p4,
            size=x3.shape[-2:],
            mode="nearest",
        )
        return {
            "p3": self.head3(self.smooth3(p3)),
            "p4": self.head4(self.smooth4(p4)),
            "p5": self.head5(self.smooth5(p5)),
        }


def build_detector(
    *,
    architecture: str,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    width: int = 24,
) -> nn.Module:
    """Build one supported detector architecture."""
    normalized = str(architecture).strip().lower()
    if normalized in {"tiny_single_scale", "tiny_object_detector", "yolo_nano"}:
        return TinyObjectDetector(class_names, width=width)
    if normalized in {"tiny_multiscale", "multiscale"}:
        return MultiScaleObjectDetector(class_names, width=width)
    raise ValueError(f"Unsupported detector architecture '{architecture}'")


class DeterministicMockDetector:
    """CPU-only deterministic detector used for interface smoke tests."""

    is_mock = True

    _DETECTIONS = (
        {"bbox": [0.08, 0.12, 0.22, 0.28], "confidence": 0.93},
        {"bbox": [0.38, 0.18, 0.56, 0.38], "confidence": 0.87},
        {"bbox": [0.68, 0.58, 0.86, 0.82], "confidence": 0.79},
    )

    def predict(self, processed_inputs: Dict[str, Any]) -> list[Dict[str, Any]]:
        """Return fresh copies so callers cannot mutate shared mock state."""
        del processed_inputs
        return [
            {
                "bbox": list(detection["bbox"]),
                "confidence": float(detection["confidence"]),
            }
            for detection in self._DETECTIONS
        ]


def load_detector_checkpoint(
    checkpoint_path: str,
    *,
    class_names: Iterable[str] = DEFAULT_CLASS_NAMES,
    width: int = 24,
) -> tuple[nn.Module, Dict[str, Any]]:
    """
    Load a safe state-dict checkpoint and construct its detector.

    Supported checkpoint formats are a plain state dict or a dictionary with
    ``state_dict``/``model_state_dict`` plus optional ``class_names`` and
    ``model_config`` metadata.
    """
    try:
        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu")

    metadata: Dict[str, Any] = {}
    if isinstance(payload, dict) and (
        "state_dict" in payload or "model_state_dict" in payload
    ):
        state_dict = payload.get("state_dict", payload.get("model_state_dict"))
        metadata = {
            key: value
            for key, value in payload.items()
            if key not in {"state_dict", "model_state_dict"}
        }
    elif isinstance(payload, dict) and all(
        isinstance(value, torch.Tensor) for value in payload.values()
    ):
        state_dict = payload
    else:
        raise ValueError(
            "Unsupported detector checkpoint format; expected a state dict"
        )

    configured_names = metadata.get("class_names", tuple(class_names))
    model_config = metadata.get("model_config", {})
    configured_width = int(model_config.get("width", width))
    architecture = model_config.get("architecture")
    if not architecture:
        architecture = (
            "tiny_multiscale"
            if any(str(key).startswith("lateral") for key in state_dict)
            else "tiny_single_scale"
        )
    model = build_detector(
        architecture=str(architecture),
        class_names=configured_names,
        width=configured_width,
    )
    normalized_state = {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }
    model.load_state_dict(normalized_state, strict=True)
    return model, metadata
