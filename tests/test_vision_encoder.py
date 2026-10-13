from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn

from shared.vision_encoder import (
    SharedVisionEncoder,
    VisionEncoderError,
)


class FakeVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.spatial_merge_size = 2


class FakeVisionModel:
    def __init__(self, feature_dim=6):
        self.model = SimpleNamespace(visual=FakeVisual())
        self.feature_dim = feature_dim
        self.calls = 0

    def parameters(self):
        return self.model.visual.parameters()

    def get_image_features(self, pixel_values, image_grid_thw):
        self.calls += 1
        token_count = int(
            image_grid_thw.prod(-1)[0].item()
            // self.model.visual.spatial_merge_size ** 2
        )
        value = float(pixel_values[0, 0].item())
        features = torch.full(
            (token_count, self.feature_dim),
            value,
            device=pixel_values.device,
        )
        return SimpleNamespace(pooler_output=(features,))


class FakeProcessor:
    class ImageProcessor:
        merge_size = 2

    image_processor = ImageProcessor()

    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt"
        value = images.getpixel((0, 0))[0]
        return {
            "pixel_values": torch.full((24, 8), float(value)),
            "image_grid_thw": torch.tensor([[1, 4, 6]]),
        }


class FakeRuntime:
    def __init__(self):
        self.model = FakeVisionModel()
        self.processor = FakeProcessor()
        self.sessions = 0

    @contextmanager
    def session(self, adapter_name=None):
        assert adapter_name is None
        self.sessions += 1
        yield SimpleNamespace(
            model=self.model,
            processor=self.processor,
            adapter_name=None,
        )


@pytest.fixture
def fake_runtime(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(
        "shared.vision_encoder.get_shared_mllm_runtime",
        lambda config: runtime,
    )
    return runtime


def encoder_config(**overrides):
    config = {
        "type": "shared_mllm",
        "feature_dim": 4,
        "projection": "adaptive_avg_pool",
        "shared_mllm": {
            "model_path": "fake-model",
            "device": "cpu",
            "precision": "fp32",
        },
    }
    config.update(overrides)
    return config


def save_image(path: Path, value: int) -> Path:
    Image.new("RGB", (96, 64), color=(value, value, value)).save(path)
    return path


def test_encode_returns_projected_spatial_tokens(
    fake_runtime,
    tmp_path,
):
    image_path = save_image(tmp_path / "scene.png", 32)
    encoder = SharedVisionEncoder(encoder_config())

    encoded = encoder.encode(str(image_path))

    assert encoded["features"].shape == (6, 4)
    assert encoded["features"].device.type == "cpu"
    assert torch.all(encoded["features"] == 32)
    assert encoded["grid_size"] == (2, 3)
    assert encoded["original_size"] == (96, 64)
    assert encoded["source_feature_dim"] == 6
    assert encoded["feature_dim"] == 4
    assert fake_runtime.sessions == 1
    assert fake_runtime.model.calls == 1


def test_encode_pair_returns_token_wise_difference(
    fake_runtime,
    tmp_path,
):
    before = save_image(tmp_path / "before.png", 10)
    after = save_image(tmp_path / "after.png", 18)
    encoder = SharedVisionEncoder(encoder_config())

    encoded = encoder.encode_pair(str(before), str(after))

    assert encoded["features_t1"].shape == (6, 4)
    assert torch.all(encoded["diff_features"] == 8)
    assert encoded["grid_size"] == (2, 3)
    assert fake_runtime.sessions == 2


def test_identity_projection_rejects_dimension_mismatch(
    fake_runtime,
    tmp_path,
):
    image_path = save_image(tmp_path / "scene.png", 32)
    encoder = SharedVisionEncoder(
        encoder_config(projection="identity")
    )

    with pytest.raises(VisionEncoderError, match="identity projection"):
        encoder.encode(str(image_path))


def test_missing_image_and_invalid_config_fail_explicitly(
    fake_runtime,
    tmp_path,
):
    encoder = SharedVisionEncoder(encoder_config())
    with pytest.raises(FileNotFoundError):
        encoder.encode(str(tmp_path / "missing.png"))

    with pytest.raises(VisionEncoderError, match="shared_mllm"):
        SharedVisionEncoder({"type": "shared_mllm"})

    with pytest.raises(VisionEncoderError, match="Unsupported"):
        SharedVisionEncoder({
            **encoder_config(),
            "type": "independent_backbone",
        })
