"""Shared lightweight Earth-observation encoder and checkpoint runtime."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Sequence
import weakref

import torch
from torch import nn


class DepthwiseSeparableBlock(nn.Module):
    """Low-cost spatial block used by the EO feature pyramid."""

    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply one depthwise-separable spatial block."""
        return self.block(inputs)


class LightweightEOEncoder(nn.Module):
    """Small four-scale encoder shared by classification and segmentation heads."""

    architecture = "lightweight_eo_v1"

    def __init__(self, *, width: int = 24) -> None:
        super().__init__()
        if width <= 0:
            raise ValueError("width must be positive")
        self.width = int(width)
        self.output_channels = (
            self.width,
            self.width * 2,
            self.width * 4,
            self.width * 8,
        )
        self.stem = nn.Sequential(
            nn.Conv2d(3, self.width, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.width),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            DepthwiseSeparableBlock(self.width, self.output_channels[0], stride=2),
            DepthwiseSeparableBlock(self.output_channels[0], self.output_channels[0]),
        )
        self.stage2 = nn.Sequential(
            DepthwiseSeparableBlock(self.output_channels[0], self.output_channels[1], stride=2),
            DepthwiseSeparableBlock(self.output_channels[1], self.output_channels[1]),
        )
        self.stage3 = nn.Sequential(
            DepthwiseSeparableBlock(self.output_channels[1], self.output_channels[2], stride=2),
            DepthwiseSeparableBlock(self.output_channels[2], self.output_channels[2]),
        )
        self.stage4 = nn.Sequential(
            DepthwiseSeparableBlock(self.output_channels[2], self.output_channels[3], stride=2),
            DepthwiseSeparableBlock(self.output_channels[3], self.output_channels[3]),
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return stride 4, 8, 16, and 32 feature maps."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("EO encoder expects [batch, 3, height, width]")
        stem = self.stem(images)
        f1 = self.stage1(stem)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return f1, f2, f3, f4


class SegFormerEOEncoder(nn.Module):
    """SegFormer-B0/MiT-B0 feature pyramid backed by Transformers."""

    architecture = "segformer_b0"

    def __init__(self, model: nn.Module | None = None) -> None:
        """Build the standard B0 hierarchy or wrap a local pretrained model."""
        super().__init__()
        from transformers import SegformerConfig, SegformerModel

        if model is None:
            config = SegformerConfig(
                num_encoder_blocks=4,
                depths=[2, 2, 2, 2],
                hidden_sizes=[32, 64, 160, 256],
                num_attention_heads=[1, 2, 5, 8],
                sr_ratios=[8, 4, 2, 1],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                mlp_ratios=[4, 4, 4, 4],
            )
            model = SegformerModel(config)
        self.model = model
        self.output_channels = tuple(int(value) for value in model.config.hidden_sizes)

    @classmethod
    def from_local_pretrained(cls, path: str | Path) -> "SegFormerEOEncoder":
        """Load an offline local SegFormer checkpoint without network access."""
        from transformers import SegformerModel

        model = SegformerModel.from_pretrained(
            str(Path(path).expanduser().resolve()),
            local_files_only=True,
        )
        return cls(model)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return the four spatial MiT feature maps."""
        outputs = self.model(
            pixel_values=images,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = tuple(outputs.hidden_states or ())
        if len(hidden_states) != 4 or any(state.ndim != 4 for state in hidden_states):
            raise RuntimeError("SegFormer encoder did not return four spatial feature maps")
        return hidden_states


EOEncoder = LightweightEOEncoder | SegFormerEOEncoder


def build_eo_encoder(
    architecture: str,
    *,
    width: int = 24,
    pretrained_model_path: str | Path | None = None,
) -> EOEncoder:
    """Build one supported shared encoder architecture."""
    normalized = str(architecture).strip().lower()
    if normalized in {"lightweight_eo_v1", "lightweight", "tiny"}:
        if pretrained_model_path:
            raise ValueError("lightweight_eo_v1 does not accept a pretrained model directory")
        return LightweightEOEncoder(width=width)
    if normalized in {"segformer_b0", "mit_b0", "segformer-b0"}:
        return (
            SegFormerEOEncoder.from_local_pretrained(pretrained_model_path)
            if pretrained_model_path
            else SegFormerEOEncoder()
        )
    raise ValueError(f"Unsupported shared EO encoder architecture: {architecture}")


def file_sha256(path: str | Path) -> str:
    """Hash one deployment artifact without loading it into memory."""
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_encoder_checkpoint(
    path: str | Path,
    encoder: EOEncoder,
    *,
    preprocessing_id: str,
    training_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Serialize a versioned shared-encoder checkpoint."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 1,
        "architecture": encoder.architecture,
        "model_config": (
            {"width": encoder.width}
            if isinstance(encoder, LightweightEOEncoder)
            else {"segformer_config": encoder.model.config.to_dict()}
        ),
        "preprocessing_id": str(preprocessing_id),
        "state_dict": encoder.state_dict(),
        "training_metadata": dict(training_metadata or {}),
    }, target)
    return target


def load_encoder_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[EOEncoder, dict[str, Any]]:
    """Restore and strictly validate a shared-encoder checkpoint."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Shared EO encoder checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("EO encoder checkpoint must contain an object")
    architecture = payload.get("architecture")
    config = payload.get("model_config", {})
    if architecture == LightweightEOEncoder.architecture:
        encoder: EOEncoder = LightweightEOEncoder(width=int(config.get("width", 24)))
    elif architecture == SegFormerEOEncoder.architecture:
        from transformers import SegformerConfig, SegformerModel

        segformer_config = SegformerConfig.from_dict(config["segformer_config"])
        encoder = SegFormerEOEncoder(SegformerModel(segformer_config))
    else:
        raise ValueError(f"Unsupported EO encoder architecture: {architecture}")
    encoder.load_state_dict(payload["state_dict"], strict=True)
    encoder.to(map_location)
    return encoder, dict(payload)


_ENCODER_CACHE: weakref.WeakValueDictionary[str, nn.Module] = (
    weakref.WeakValueDictionary()
)
_ENCODER_METADATA: dict[str, dict[str, Any]] = {}


def get_shared_eo_encoder(
    checkpoint: str | Path,
    *,
    device: str,
    dtype: torch.dtype,
) -> tuple[EOEncoder, dict[str, Any]]:
    """Return one process-shared encoder instance for an exact deployment identity."""
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Shared EO encoder checkpoint not found: {path}")
    identity = f"{path}|{file_sha256(path)}|{device}|{dtype}"
    cached = _ENCODER_CACHE.get(identity)
    if cached is not None:
        return cached, dict(_ENCODER_METADATA[identity])
    encoder, metadata = load_encoder_checkpoint(path)
    encoder.to(device=device, dtype=dtype)
    encoder.eval()
    _ENCODER_CACHE[identity] = encoder
    _ENCODER_METADATA[identity] = dict(metadata)
    return encoder, metadata


def parameter_count(module: nn.Module) -> int:
    """Return the number of scalar parameters owned by a module."""
    return sum(parameter.numel() for parameter in module.parameters())


def configure_encoder_trainability(encoder: EOEncoder, mode: str) -> None:
    """Apply the controlled B0/B1 encoder policy."""
    normalized = str(mode).strip().lower()
    if normalized not in {"full", "frozen", "last_stage"}:
        raise ValueError(f"Unsupported encoder train mode: {mode}")
    for parameter in encoder.parameters():
        parameter.requires_grad_(normalized == "full")
    if normalized != "last_stage":
        return
    if isinstance(encoder, LightweightEOEncoder):
        modules: Sequence[nn.Module] = (encoder.stage4,)
    elif isinstance(encoder, SegFormerEOEncoder):
        if hasattr(encoder.model, "stages"):
            modules = (encoder.model.stages[-1],)
        elif hasattr(encoder.model, "encoder"):
            block = encoder.model.encoder.block[-1]
            layer_norm = encoder.model.encoder.layer_norm[-1]
            modules = (block, layer_norm)
        else:
            raise RuntimeError("Unsupported Transformers SegFormer module layout")
    else:  # pragma: no cover - EOEncoder is a closed union
        raise TypeError(f"Unsupported encoder type: {type(encoder).__name__}")
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)


def set_encoder_training_mode(encoder: EOEncoder, training: bool) -> None:
    """Keep frozen stages deterministic while enabling the selected trainable stage."""
    if not training:
        encoder.eval()
        return
    parameters = tuple(encoder.parameters())
    if parameters and all(parameter.requires_grad for parameter in parameters):
        encoder.train()
        return
    encoder.eval()
    if not any(parameter.requires_grad for parameter in parameters):
        return
    if isinstance(encoder, LightweightEOEncoder):
        trainable_modules: Sequence[nn.Module] = (encoder.stage4,)
    elif isinstance(encoder, SegFormerEOEncoder):
        if hasattr(encoder.model, "stages"):
            trainable_modules = (encoder.model.stages[-1],)
        elif hasattr(encoder.model, "encoder"):
            trainable_modules = (
                encoder.model.encoder.block[-1],
                encoder.model.encoder.layer_norm[-1],
            )
        else:
            raise RuntimeError("Unsupported Transformers SegFormer module layout")
    else:  # pragma: no cover - EOEncoder is a closed union
        raise TypeError(f"Unsupported encoder type: {type(encoder).__name__}")
    for module in trainable_modules:
        module.train()


__all__: Sequence[str] = (
    "LightweightEOEncoder",
    "SegFormerEOEncoder",
    "EOEncoder",
    "build_eo_encoder",
    "configure_encoder_trainability",
    "DepthwiseSeparableBlock",
    "file_sha256",
    "get_shared_eo_encoder",
    "load_encoder_checkpoint",
    "parameter_count",
    "save_encoder_checkpoint",
    "set_encoder_training_mode",
)
