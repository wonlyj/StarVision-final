from pathlib import Path

import torch
from PIL import Image

from modules.base_module import BaseModule
from modules.scene_classification.src.model import (
    SceneClassificationModel,
    save_scene_checkpoint,
)
from modules.scene_classification.src.module import SceneClassificationModule
from shared.eo_encoder import LightweightEOEncoder, save_encoder_checkpoint
from shared.qwen_eo_heads import QwenSceneTokenHead, save_qwen_head_checkpoint


def test_scene_default_deployment_paths_are_module_local() -> None:
    assert SceneClassificationModule.weight_files == {
        "encoder": "modules/scene_classification/weights/eo_encoder.pth",
        "head": "modules/scene_classification/weights/scene_classifier.pth",
        "qwen_head": "modules/scene_classification/weights/qwen_scene_head.pth",
    }


def test_scene_module_mock_contract(tmp_path: Path) -> None:
    image = tmp_path / "scene.png"
    Image.new("RGB", (32, 24), color=(20, 40, 80)).save(image)
    module = SceneClassificationModule({"mock_mode": True, "device": "cpu"})

    result = module({"image": str(image), "top_k": 3})

    assert isinstance(module, BaseModule)
    assert "__call__" not in SceneClassificationModule.__dict__
    assert result["status"] == "success"
    assert result["module"] == "scene_classification"
    assert result["label"] == result["top_k"][0]["label"]
    assert len(result["top_k"]) == 3
    assert sum(item["confidence"] for item in result["top_k"]) <= 1.000001


def test_scene_default_returns_only_the_primary_class(tmp_path: Path) -> None:
    image = tmp_path / "scene.png"
    Image.new("RGB", (32, 24), color=(20, 40, 80)).save(image)
    module = SceneClassificationModule({"mock_mode": True, "device": "cpu"})

    result = module({"image": str(image)})

    assert result["status"] == "success"
    assert len(result["top_k"]) == 1
    assert result["label"] == result["top_k"][0]["label"]


def test_scene_production_checkpoint_uses_shared_encoder(tmp_path: Path) -> None:
    encoder = LightweightEOEncoder(width=4)
    encoder_path = tmp_path / "eo_encoder.pth"
    save_encoder_checkpoint(encoder_path, encoder, preprocessing_id="test-v1")
    model = SceneClassificationModel(encoder, num_classes=2)
    head_path = tmp_path / "scene_head.pth"
    save_scene_checkpoint(head_path, model, ["airport", "forest"], encoder_path)
    image = tmp_path / "scene.png"
    Image.new("RGB", (32, 32), color=(80, 40, 20)).save(image)

    module = SceneClassificationModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "encoder_checkpoint": str(encoder_path),
        "checkpoint": str(head_path),
        "input_size": [32, 32],
    })
    result = module({"image": str(image), "top_k": 2})

    assert result["status"] == "success"
    assert {item["label"] for item in result["top_k"]} == {"airport", "forest"}
    assert torch.isfinite(torch.tensor(result["confidence"]))


def test_scene_qwen_route_uses_shared_visual_tokens(tmp_path: Path, monkeypatch) -> None:
    """Route A loads only its head and consumes the shared Qwen token API."""
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (32, 24), color=(20, 40, 60)).save(image_path)
    head_path = tmp_path / "qwen_scene.pth"
    save_qwen_head_checkpoint(
        head_path,
        QwenSceneTokenHead(8, 2, hidden_dim=16),
        class_names=("airport", "forest"),
        label_map_id="nwpu-resisc45-v1",
    )

    class FakeEncoder:
        """Return deterministic visual tokens."""

        def __init__(self, config):
            assert config["shared_mllm"]["model_path"] == "fake-qwen"

        def encode(self, path):
            assert Path(path) == image_path
            return {"features": torch.ones(4, 8), "grid_size": (2, 2)}

    monkeypatch.setattr(
        "modules.scene_classification.src.module.SharedVisionEncoder",
        FakeEncoder,
    )
    module = SceneClassificationModule({
        "mock_mode": False,
        "backend": "qwen_tokens",
        "qwen_checkpoint": str(head_path),
        "device": "cpu",
        "precision": "fp32",
        "vision_encoder": {"type": "shared_mllm"},
        "shared_mllm": {"model_path": "fake-qwen"},
    })
    result = module({"image": str(image_path), "top_k": 2})
    assert result["status"] == "success"
    assert len(result["top_k"]) == 2
