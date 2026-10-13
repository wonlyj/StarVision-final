"""Browser-safe capability catalog for the eight StarVision task modules."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Mapping, Tuple

from backend.domain.errors import InvalidModuleRequest
from shared.attribute_filters import SUPPORTED_COLOR_FILTERS
from shared.object_labels import normalize_object_type


@dataclass(frozen=True)
class ModuleCapability:
    """Static Web contract for one registered algorithm module."""

    name: str
    display_name: str
    description: str
    required_asset_roles: Tuple[str, ...]
    required_parameters: Tuple[str, ...] = ()
    optional_parameters: Dict[str, Dict[str, Any]] | None = None
    result_artifact_kinds: Tuple[str, ...] = ()
    input_schema_version: str = "1.0"
    output_schema_version: str = "1.0"

    def to_public_dict(self, runtime_state: str = "unloaded") -> Dict[str, Any]:
        """Return metadata safe to expose without importing model packages."""
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "enabled": True,
            "runtime_state": runtime_state,
            "required_asset_roles": list(self.required_asset_roles),
            "required_parameters": list(self.required_parameters),
            "optional_parameters": self.optional_parameters or {},
            "result_artifact_kinds": list(self.result_artifact_kinds),
            "input_schema_version": self.input_schema_version,
            "output_schema_version": self.output_schema_version,
        }


MODULE_CATALOG: Dict[str, ModuleCapability] = {
    "change_detection": ModuleCapability(
        name="change_detection",
        display_name="双时相变化检测",
        description="检测两期遥感影像中的像素级变化和变化对象。",
        required_asset_roles=("image_t1", "image_t2"),
        optional_parameters={
            "confidence_threshold": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "default": 0.5,
            },
        },
        result_artifact_kinds=("change_mask",),
        input_schema_version="1.1",
    ),
    "change_captioning": ModuleCapability(
        name="change_captioning",
        display_name="双时相变化描述",
        description="使用自然语言描述两期遥感影像的变化。",
        required_asset_roles=("image_t1", "image_t2"),
        optional_parameters={
            "language": {"type": "string", "enum": ["zh", "en"], "default": "zh"},
            "detailed": {"type": "boolean", "default": True},
        },
    ),
    "image_captioning": ModuleCapability(
        name="image_captioning",
        display_name="遥感影像描述",
        description="生成单幅遥感影像的自然语言描述。",
        required_asset_roles=("image",),
        optional_parameters={
            "language": {"type": "string", "enum": ["zh", "en"], "default": "zh"},
            "style": {
                "type": "string",
                "enum": ["detailed", "concise", "bullet_points"],
                "default": "detailed",
            },
        },
    ),
    "visual_qa": ModuleCapability(
        name="visual_qa",
        display_name="遥感视觉问答",
        description="回答与单幅遥感影像有关的自然语言问题。",
        required_asset_roles=("image",),
        required_parameters=("question",),
        optional_parameters={
            "language": {"type": "string", "enum": ["zh", "en"], "default": "zh"},
        },
        input_schema_version="1.1",
    ),
    "visual_grounding": ModuleCapability(
        name="visual_grounding",
        display_name="视觉定位",
        description="根据文本指代表达定位遥感影像中的目标。",
        required_asset_roles=("image",),
        required_parameters=("referring_expression",),
        result_artifact_kinds=("grounding_overlay",),
    ),
    "object_counting": ModuleCapability(
        name="object_counting",
        display_name="目标计数",
        description="统计遥感影像中指定类型目标的数量。",
        required_asset_roles=("image",),
        required_parameters=("object_type",),
        optional_parameters={
            "region": {"type": "string"},
            "region_bbox": {
                "type": "array",
                "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "minItems": 4,
                "maxItems": 4,
            },
            "attribute_filters": {
                "type": "object",
                "properties": {
                    "color": {
                        "type": "string",
                        "enum": list(SUPPORTED_COLOR_FILTERS),
                    },
                },
                "required": ["color"],
                "additionalProperties": False,
            },
        },
        result_artifact_kinds=("counting_overlay",),
        input_schema_version="1.2",
        output_schema_version="1.1",
    ),
    "scene_classification": ModuleCapability(
        name="scene_classification",
        display_name="场景分类",
        description="对遥感影像进行 NWPU-RESISC45 场景分类。",
        required_asset_roles=("image",),
        optional_parameters={
            "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 1},
        },
        input_schema_version="1.1",
    ),
    "semantic_segmentation": ModuleCapability(
        name="semantic_segmentation",
        display_name="语义分割",
        description="生成 ISPRS Potsdam 六类地物语义分割结果。",
        required_asset_roles=("image",),
        result_artifact_kinds=(
            "segmentation_mask",
            "segmentation_preview",
            "segmentation_overlay",
        ),
    ),
}


def get_capability(module_name: str) -> ModuleCapability | None:
    """Return a capability only from the fixed allow-list."""
    return MODULE_CATALOG.get(module_name)


_REQUIRED_PARAMETER_TYPES: Dict[str, Dict[str, str]] = {
    "visual_qa": {"question": "string"},
    "visual_grounding": {"referring_expression": "string"},
    "object_counting": {"object_type": "string"},
}


def validate_direct_request(
    capability: ModuleCapability,
    asset_roles: Tuple[Tuple[str, str], ...],
    parameters: Mapping[str, Any],
) -> Dict[str, Any]:
    """Validate a direct execution request against the fixed Web contract."""
    roles = [role for _asset_id, role in asset_roles]
    if len(roles) != len(set(roles)):
        raise InvalidModuleRequest(
            "Asset roles cannot be duplicated",
            code="INVALID_ASSET_ROLE",
        )
    if set(roles) != set(capability.required_asset_roles):
        raise InvalidModuleRequest(
            f"{capability.name} requires asset roles: "
            + ", ".join(capability.required_asset_roles),
            code="INVALID_ASSET_ROLE",
        )

    optional = capability.optional_parameters or {}
    required_types = _REQUIRED_PARAMETER_TYPES.get(capability.name, {})
    allowed = set(optional) | set(capability.required_parameters)
    unknown = sorted(set(parameters) - allowed)
    if unknown:
        raise InvalidModuleRequest(
            "Undeclared module parameters: " + ", ".join(unknown)
        )

    normalized: Dict[str, Any] = {}
    for name in capability.required_parameters:
        if name not in parameters:
            raise InvalidModuleRequest(f"Missing required parameter: {name}")
        normalized[name] = _validate_value(
            name,
            parameters[name],
            {"type": required_types.get(name, "string")},
        )

    for name, contract in optional.items():
        if name in parameters:
            normalized[name] = _validate_value(name, parameters[name], contract)
        elif "default" in contract:
            normalized[name] = contract["default"]
    if capability.name == "object_counting":
        normalized["object_type"] = normalize_object_type(
            normalized["object_type"]
        )
        region_bbox = normalized.get("region_bbox")
        normalized["counting_mode"] = (
            "regional"
            if region_bbox is not None or normalized.get("region")
            else "overall"
        )
        if region_bbox is not None and (
            region_bbox[2] <= region_bbox[0]
            or region_bbox[3] <= region_bbox[1]
        ):
            raise InvalidModuleRequest(
                "region_bbox must satisfy x2 > x1 and y2 > y1"
            )
    return normalized


def _validate_value(name: str, value: Any, contract: Mapping[str, Any]) -> Any:
    expected = contract.get("type")
    valid = True
    if expected == "string":
        valid = isinstance(value, str) and bool(value.strip())
    elif expected == "boolean":
        valid = isinstance(value, bool)
    elif expected == "integer":
        valid = isinstance(value, int) and not isinstance(value, bool)
    elif expected == "number":
        valid = isinstance(value, (int, float)) and not isinstance(value, bool)
        if valid and isinstance(value, float) and not math.isfinite(value):
            valid = False
    elif expected == "object":
        valid = isinstance(value, Mapping)
    elif expected == "array":
        valid = isinstance(value, (list, tuple))
    if not valid:
        raise InvalidModuleRequest(f"Invalid value for parameter: {name}")
    if expected == "object":
        properties = contract.get("properties", {})
        required = contract.get("required", [])
        missing = [key for key in required if key not in value]
        if missing:
            raise InvalidModuleRequest(
                f"Missing required nested parameter: {name}.{missing[0]}"
            )
        if contract.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(properties))
            if unknown:
                raise InvalidModuleRequest(
                    f"Undeclared nested parameter: {name}.{unknown[0]}"
                )
        return {
            key: _validate_value(f"{name}.{key}", item, properties[key])
            for key, item in value.items()
            if key in properties
        }
    if expected == "array":
        if "minItems" in contract and len(value) < contract["minItems"]:
            raise InvalidModuleRequest(f"Too few items for parameter: {name}")
        if "maxItems" in contract and len(value) > contract["maxItems"]:
            raise InvalidModuleRequest(f"Too many items for parameter: {name}")
        item_contract = contract.get("items", {})
        return [
            _validate_value(f"{name}[{index}]", item, item_contract)
            for index, item in enumerate(value)
        ]
    if "enum" in contract and value not in contract["enum"]:
        raise InvalidModuleRequest(f"Invalid enum value for parameter: {name}")
    if "minimum" in contract and value < contract["minimum"]:
        raise InvalidModuleRequest(f"Parameter below minimum: {name}")
    if "maximum" in contract and value > contract["maximum"]:
        raise InvalidModuleRequest(f"Parameter above maximum: {name}")
    return value.strip() if isinstance(value, str) else value
