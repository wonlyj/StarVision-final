from pathlib import Path

import pytest

from modules.base_module import BaseModule
from modules.flood_change_captioning.src.module import FloodChangeCaptioningModule
from modules.flood_change_captioning.src.runtime import forbidden_caption_reason
from orchestrator.src.tool_registry import ToolRegistry


def _images(tmp_path: Path) -> tuple[str, str]:
    for name in ("before.ppm", "after.ppm"):
        (tmp_path / name).write_bytes(b"P6\n1 1\n255\n\x00\x00\x00")
    return str(tmp_path / "before.ppm"), str(tmp_path / "after.ppm")


def test_module_inherits_base_without_overriding_call_and_registers_directly(tmp_path: Path):
    module = FloodChangeCaptioningModule({"mock_mode": True})

    assert isinstance(module, BaseModule)
    assert "__call__" not in FloodChangeCaptioningModule.__dict__
    registry = ToolRegistry()
    registry.register(module)
    assert registry.describe("flood_change_captioning") is module


def test_no_water_evidence_uses_fixed_conservative_caption_without_generator(tmp_path: Path):
    before, after = _images(tmp_path)
    module = FloodChangeCaptioningModule({
        "mock_mode": True,
        "mock_evidence_scores": {"construction_or_removal": 0.99},
    })

    result = module({"image_t1": before, "image_t2": after, "language": "en"})

    assert result["status"] == "success"
    assert result["caption"] == "No clear flood-related change is visible."
    assert result["flood_evidence"]["flood_specific"] is False


def test_positive_mock_path_preserves_natural_caption_and_warning(tmp_path: Path):
    before, after = _images(tmp_path)
    module = FloodChangeCaptioningModule({
        "mock_mode": True,
        "mock_evidence_scores": {"expanded_water": 0.95, "cloud_or_shadow": 0.9},
        "mock_generated_caption": "Floodwater has expanded across the southern road.",
    })

    result = module({"image_t1": before, "image_t2": after, "language": "en"})

    assert result["status"] == "success"
    assert result["caption"] == "Floodwater has expanded across the southern road."
    assert "possible_cloud_or_shadow_change" in result["quality_warnings"]


def test_production_mode_fails_immediately_when_weights_are_missing():
    with pytest.raises(FileNotFoundError, match="evidence checkpoint"):
        FloodChangeCaptioningModule({
            "mock_mode": False,
            "evidence_checkpoint": "does-not-exist.safetensors",
            "lora_adapter_path": "does-not-exist-lora",
            "thresholds_path": "does-not-exist-thresholds.json",
            "shared_mllm": {"model_path": "fake-base"},
        })


def test_output_filter_allows_authorized_severity_loss_cause_and_destruction_claims():
    caption = "The level 3 flood caused $2 million in losses and permanently destroyed buildings."

    assert forbidden_caption_reason(caption) is None
    assert forbidden_caption_reason("The flood killed ten people.") == "casualties"
