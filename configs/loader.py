"""Load, merge, validate, and normalize StarVision configuration."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional
import os

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
ENV_PREFIX = "STARVISION__"


class ConfigError(ValueError):
    """Raised when a configuration file or override is invalid."""


def load_config(
    config_path: Optional[str] = None,
    overrides: Optional[Iterable[str] | Mapping[str, Any]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """
    Load the default configuration and merge an optional user configuration.

    Overrides use dotted keys, for example ``system.device=cpu``. Environment
    variables use double underscores, for example
    ``STARVISION__SYSTEM__DEVICE=cpu``.
    """
    base = _read_yaml(DEFAULT_CONFIG_PATH)
    selected_path = (
        Path(config_path).expanduser()
        if config_path
        else DEFAULT_CONFIG_PATH
    )
    if not selected_path.is_absolute():
        selected_path = PROJECT_ROOT / selected_path
    selected_path = selected_path.resolve()

    if selected_path != DEFAULT_CONFIG_PATH.resolve():
        custom = _read_yaml(selected_path)
        _deep_merge(base, custom)

    _apply_environment_overrides(
        base,
        os.environ if environ is None else environ,
    )
    _apply_overrides(base, overrides)
    _validate_config(base)
    _normalize_paths(base)
    base["_meta"] = {
        "project_root": str(PROJECT_ROOT),
        "config_path": str(selected_path),
    }
    return base


def load_module_config(
    module_name: str,
    global_config: Mapping[str, Any],
    module_config_path: Optional[str] = None,
    overrides: Optional[Iterable[str] | Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return one module's merged configuration."""
    modules = build_module_configs(global_config)
    if module_name not in modules:
        raise ConfigError(f"Unknown module '{module_name}'")

    config = deepcopy(modules[module_name])
    if module_config_path:
        path = Path(module_config_path).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        _deep_merge(config, _read_yaml(path.resolve()))
    _apply_overrides(config, overrides)
    return config


def build_module_configs(
    global_config: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Build module configs with system defaults and shared MLLM settings."""
    modules = deepcopy(global_config.get("modules", {}))
    system = global_config.get("system", {})
    orchestrator = global_config.get("orchestrator", {})
    shared_mllm = {
        "model_path": orchestrator.get("mllm_model", ""),
        "precision": orchestrator.get("mllm_precision", "int4"),
        "fallback_precisions": orchestrator.get(
            "mllm_fallback_precisions",
            ["int8", "fp16"],
        ),
        "local_files_only": orchestrator.get(
            "mllm_local_files_only",
            True,
        ),
        "max_loaded_adapters": orchestrator.get(
            "mllm_max_loaded_adapters",
            1,
        ),
        "device": system.get("device", "cuda:0"),
        "trust_remote_code": True,
    }

    for module_name, module_config in modules.items():
        module_config.setdefault("device", system.get("device", "cuda:0"))
        module_config.setdefault(
            "precision",
            system.get("precision", "fp16"),
        )
        module_config["shared_mllm"] = deepcopy(shared_mllm)
        if module_name == "visual_grounding":
            vision_encoder = module_config.setdefault(
                "vision_encoder",
                {},
            )
            if not isinstance(vision_encoder, MutableMapping):
                raise ConfigError(
                    "modules.visual_grounding.vision_encoder "
                    "must be an object"
                )
            vision_encoder["shared_mllm"] = deepcopy(shared_mllm)
    return modules


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ConfigError(f"Cannot load configuration '{path}': {error}") from error
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration root must be an object: {path}")
    return data


def _deep_merge(
    target: MutableMapping[str, Any],
    source: Mapping[str, Any],
) -> MutableMapping[str, Any]:
    for key, value in source.items():
        if (
            isinstance(value, Mapping)
            and isinstance(target.get(key), MutableMapping)
        ):
            _deep_merge(target[key], value)
        else:
            target[key] = deepcopy(value)
    return target


def _apply_environment_overrides(
    config: MutableMapping[str, Any],
    environ: Mapping[str, str],
) -> None:
    for name, raw_value in environ.items():
        if not name.startswith(ENV_PREFIX):
            continue
        path = [
            component.lower()
            for component in name[len(ENV_PREFIX):].split("__")
            if component
        ]
        if not path:
            continue
        _set_nested(config, path, _parse_value(raw_value))


def _apply_overrides(
    config: MutableMapping[str, Any],
    overrides: Optional[Iterable[str] | Mapping[str, Any]],
) -> None:
    if not overrides:
        return

    if isinstance(overrides, Mapping):
        items = overrides.items()
    else:
        parsed = []
        for override in overrides:
            key, separator, raw_value = override.partition("=")
            if not separator or not key.strip():
                raise ConfigError(
                    f"Invalid override '{override}'. Expected key=value."
                )
            parsed.append((key, _parse_value(raw_value)))
        items = parsed

    for key, value in items:
        path = [component.strip() for component in str(key).split(".")]
        if not all(path):
            raise ConfigError(f"Invalid override path '{key}'")
        _set_nested(config, path, value)


def _set_nested(
    config: MutableMapping[str, Any],
    path: Iterable[str],
    value: Any,
) -> None:
    components = list(path)
    current = config
    for component in components[:-1]:
        existing = current.get(component)
        if existing is None:
            current[component] = {}
        elif not isinstance(existing, MutableMapping):
            raise ConfigError(
                f"Cannot set nested value below non-object key '{component}'"
            )
        current = current[component]
    current[components[-1]] = value


def _parse_value(value: str) -> Any:
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid override value '{value}': {error}") from error


def _validate_config(config: Mapping[str, Any]) -> None:
    for section in ("system", "orchestrator", "modules", "datasets"):
        if not isinstance(config.get(section), Mapping):
            raise ConfigError(f"Configuration section '{section}' is required")

    system = config["system"]
    if not isinstance(system.get("device"), str):
        raise ConfigError("system.device must be a string")
    if system.get("precision") not in {"fp32", "fp16", "bf16", "int8", "int4"}:
        raise ConfigError("system.precision has an unsupported value")

    orchestrator = config["orchestrator"]
    if orchestrator.get("mllm_precision") not in {
        "fp32", "fp16", "bf16", "int8", "int4",
    }:
        raise ConfigError("orchestrator.mllm_precision has an unsupported value")
    max_context = orchestrator.get("max_context_length")
    if not isinstance(max_context, int) or max_context <= 0:
        raise ConfigError(
            "orchestrator.max_context_length must be a positive integer"
        )
    temperature = orchestrator.get("temperature")
    if not isinstance(temperature, (int, float)) or temperature < 0:
        raise ConfigError("orchestrator.temperature must be non-negative")
    fallback_precisions = orchestrator.get(
        "mllm_fallback_precisions",
        ["int8", "fp16"],
    )
    if (
        not isinstance(fallback_precisions, list)
        or not fallback_precisions
        or any(
            precision not in {"fp32", "fp16", "bf16", "int8", "int4"}
            for precision in fallback_precisions
        )
    ):
        raise ConfigError(
            "orchestrator.mllm_fallback_precisions must be a non-empty "
            "list of supported precision values"
        )
    local_files_only = orchestrator.get("mllm_local_files_only", True)
    if not isinstance(local_files_only, bool):
        raise ConfigError(
            "orchestrator.mllm_local_files_only must be boolean"
        )
    max_loaded_adapters = orchestrator.get(
        "mllm_max_loaded_adapters",
        1,
    )
    if (
        not isinstance(max_loaded_adapters, int)
        or max_loaded_adapters <= 0
    ):
        raise ConfigError(
            "orchestrator.mllm_max_loaded_adapters must be a positive integer"
        )

    for module_name, module_config in config["modules"].items():
        if not isinstance(module_config, Mapping):
            raise ConfigError(
                f"modules.{module_name} must be an object"
            )
        enabled = module_config.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ConfigError(
                f"modules.{module_name}.enabled must be boolean"
            )
        mock_mode = module_config.get("mock_mode", False)
        if not isinstance(mock_mode, bool):
            raise ConfigError(
                f"modules.{module_name}.mock_mode must be boolean"
            )
        if module_name == "visual_grounding":
            vision_encoder = module_config.get("vision_encoder", {})
            if not isinstance(vision_encoder, Mapping):
                raise ConfigError(
                    "modules.visual_grounding.vision_encoder "
                    "must be an object"
                )
            feature_dim = vision_encoder.get("feature_dim")
            if (
                not isinstance(feature_dim, int)
                or isinstance(feature_dim, bool)
                or feature_dim <= 0
            ):
                raise ConfigError(
                    "modules.visual_grounding.vision_encoder.feature_dim "
                    "must be a positive integer"
                )
            head_feature_dim = module_config.get(
                "visual_feature_dim",
                feature_dim,
            )
            if head_feature_dim != feature_dim:
                raise ConfigError(
                    "modules.visual_grounding.visual_feature_dim must "
                    "match vision_encoder.feature_dim"
                )


def _normalize_paths(config: MutableMapping[str, Any]) -> None:
    orchestrator = config["orchestrator"]
    prompt_path = orchestrator.get("system_prompt_path")
    if isinstance(prompt_path, str) and prompt_path:
        orchestrator["system_prompt_path"] = str(
            _project_path(prompt_path)
        )

    model_path = orchestrator.get("mllm_model")
    if isinstance(model_path, str) and model_path:
        direct = _project_path(model_path)
        local_model = PROJECT_ROOT / "models" / Path(model_path).name
        if direct.exists():
            orchestrator["mllm_model"] = str(direct)
        elif local_model.exists():
            orchestrator["mllm_model"] = str(local_model.resolve())

    for module_config in config["modules"].values():
        for key in (
            "checkpoint",
            "encoder_checkpoint",
            "qwen_checkpoint",
            "adapter_path",
        ):
            value = module_config.get(key)
            if isinstance(value, str) and value:
                module_config[key] = str(_project_path(value))

    datasets = config["datasets"]
    for key, value in list(datasets.items()):
        if isinstance(value, str) and value:
            datasets[key] = str(_project_path(value))


def _project_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()
