from pathlib import Path

import pytest

from configs.loader import (
    ConfigError,
    PROJECT_ROOT,
    build_module_configs,
    load_config,
)


def test_scene_segmentation_modules_are_enabled_by_default_with_task_specific_encoders():
    default = load_config()
    overlay = load_config("configs/scene-segmentation.yaml")

    assert default["modules"]["scene_classification"]["enabled"] is True
    assert default["modules"]["semantic_segmentation"]["enabled"] is True
    assert overlay["modules"]["scene_classification"]["enabled"] is True
    assert overlay["modules"]["semantic_segmentation"]["enabled"] is True
    assert Path(default["modules"]["scene_classification"]["encoder_checkpoint"]) == (
        PROJECT_ROOT / "modules" / "scene_classification" / "weights" / "eo_encoder.pth"
    )
    assert Path(default["modules"]["semantic_segmentation"]["encoder_checkpoint"]) == (
        PROJECT_ROOT / "modules" / "semantic_segmentation" / "weights" / "eo_encoder.pth"
    )
    assert (
        default["modules"]["scene_classification"]["encoder_checkpoint"]
        != default["modules"]["semantic_segmentation"]["encoder_checkpoint"]
    )


def test_load_config_resolves_project_paths():
    config = load_config(environ={})

    assert config["_meta"]["project_root"] == str(PROJECT_ROOT)
    assert Path(
        config["orchestrator"]["system_prompt_path"]
    ).is_absolute()
    assert Path(config["datasets"]["vrsbench_path"]).is_absolute()
    assert Path(
        config["modules"]["visual_qa"]["adapter_path"]
    ).is_absolute()
    assert Path(
        config["modules"]["change_detection"]["checkpoint"]
    ) == (
        PROJECT_ROOT
        / "modules"
        / "change_detection"
        / "weights"
        / "change_detector.pth"
    )
    assert Path(
        config["modules"]["object_counting"]["checkpoint"]
    ) == (
        PROJECT_ROOT
        / "modules"
        / "object_counting"
        / "weights"
        / "object_detector.pth"
    )


def test_auto_router_generation_defaults_are_deterministic_and_bounded():
    config = load_config(environ={})
    orchestrator = config["orchestrator"]

    assert orchestrator["temperature"] == 0
    assert orchestrator["mllm_max_new_tokens"] == 384
    assert orchestrator["use_mllm_response_generation"] is False


def test_module_configs_include_shared_mllm_runtime():
    config = load_config(environ={})

    module_configs = build_module_configs(config)
    captioning = module_configs["image_captioning"]

    assert captioning["shared_mllm"]["model_path"] == (
        config["orchestrator"]["mllm_model"]
    )
    assert captioning["shared_mllm"]["device"] == (
        config["system"]["device"]
    )
    assert captioning["shared_mllm"]["max_loaded_adapters"] == 1
    grounding = module_configs["visual_grounding"]
    assert grounding["vision_encoder"]["shared_mllm"] == (
        grounding["shared_mllm"]
    )
    assert grounding["visual_feature_dim"] == (
        grounding["vision_encoder"]["feature_dim"]
    )
    assert grounding["precision"] == "fp32"


def test_module_config_cannot_override_shared_base_runtime():
    config = load_config(environ={})
    config["modules"]["visual_qa"]["shared_mllm"] = {
        "model_path": "other-model",
    }

    module_configs = build_module_configs(config)

    assert module_configs["visual_qa"]["shared_mllm"]["model_path"] == (
        config["orchestrator"]["mllm_model"]
    )


def test_cli_and_environment_overrides_are_typed():
    config = load_config(
        overrides=[
            "system.device=cpu",
            "orchestrator.temperature=0",
        ],
        environ={
            "STARVISION__MODULES__VISUAL_QA__ENABLED": "false",
        },
    )

    assert config["system"]["device"] == "cpu"
    assert config["orchestrator"]["temperature"] == 0
    assert config["modules"]["visual_qa"]["enabled"] is False


def test_custom_config_deep_merges_default(tmp_path):
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        "system:\n  device: cpu\n"
        "modules:\n  object_counting:\n    min_confidence: 0.7\n",
        encoding="utf-8",
    )

    config = load_config(str(custom), environ={})

    assert config["system"]["device"] == "cpu"
    assert config["system"]["name"] == "星瀚智算"
    assert config["modules"]["object_counting"]["min_confidence"] == 0.7


def test_invalid_override_and_config_are_rejected():
    with pytest.raises(ConfigError, match="key=value"):
        load_config(overrides=["system.device"], environ={})

    with pytest.raises(ConfigError, match="unsupported"):
        load_config(
            overrides=["system.precision=invalid"],
            environ={},
        )

    with pytest.raises(ConfigError, match="mock_mode"):
        load_config(
            overrides=["modules.visual_qa.mock_mode=invalid"],
            environ={},
        )

    with pytest.raises(ConfigError, match="feature_dim"):
        load_config(
            overrides=[
                "modules.visual_grounding."
                "vision_encoder.feature_dim=0"
            ],
            environ={},
        )

    with pytest.raises(ConfigError, match="must match"):
        load_config(
            overrides=[
                "modules.visual_grounding.visual_feature_dim=512"
            ],
            environ={},
        )
