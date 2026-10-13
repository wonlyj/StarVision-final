"""Public contracts for the flood-specific change captioning module."""

from __future__ import annotations

from typing import Any, Final


MODULE_NAME: Final = "flood_change_captioning"
MODULE_VERSION: Final = "0.1.0"

NO_CLEAR_FLOOD_CAPTIONS: Final[dict[str, str]] = {
    "en": "No clear flood-related change is visible.",
    "zh": "未观察到明确的洪灾相关变化。",
}

WATER_CHANGES: Final = (
    "new_water",
    "expanded_water",
    "water_color_or_turbidity_change",
    "no_visible_water_change",
)
OBJECT_TYPES: Final = ("buildings", "roads", "farmland", "vegetation", "other")
VISIBLE_DAMAGE_OBJECT_TYPES: Final = ("buildings", "roads", "other")
QUALITY_WARNINGS: Final = (
    "low_evidence_confidence",
    "possible_cloud_or_shadow_change",
    "possible_seasonal_or_illumination_change",
    "suspected_pair_misalignment",
    "change_evidence_not_flood_specific",
    "limited_spatial_precision",
    "no_visible_flood_change",
    "out_of_training_distribution",
)

INPUT_SCHEMA: Final[dict[str, Any]] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "FloodChangeCaptioningInput",
    "type": "object",
    "required": ["image_t1", "image_t2"],
    "properties": {
        "image_t1": {"type": "string", "minLength": 1},
        "image_t2": {"type": "string", "minLength": 1},
        "language": {"type": "string", "enum": ["zh", "en"], "default": "zh"},
        "detailed": {"type": "boolean", "default": True},
    },
    "additionalProperties": False,
}

FLOOD_EVIDENCE_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "required": [
        "flood_specific",
        "water_changes",
        "affected_objects",
        "spatial_directions",
        "spatial_extent",
        "obscured_or_missing_objects",
        "visible_structural_damage_objects",
        "confidence",
    ],
    "properties": {
        "flood_specific": {"type": "boolean"},
        "water_changes": {
            "type": "array",
            "uniqueItems": True,
            "items": {"type": "string", "enum": list(WATER_CHANGES)},
        },
        "affected_objects": {
            "type": "array",
            "uniqueItems": True,
            "items": {"type": "string", "enum": list(OBJECT_TYPES)},
        },
        "spatial_directions": {
            "type": "array",
            "uniqueItems": True,
            "items": {
                "type": "string",
                "enum": [
                    "north", "south", "east", "west", "northeast", "northwest",
                    "southeast", "southwest", "center", "widespread", "uncertain",
                ],
            },
        },
        "spatial_extent": {
            "type": "string",
            "enum": ["localized", "partial", "widespread", "uncertain", "not_visible"],
        },
        "obscured_or_missing_objects": {
            "type": "array",
            "uniqueItems": True,
            "items": {"type": "string", "enum": list(OBJECT_TYPES)},
        },
        "visible_structural_damage_objects": {
            "type": "array",
            "uniqueItems": True,
            "items": {"type": "string", "enum": list(VISIBLE_DAMAGE_OBJECT_TYPES)},
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "allOf": [
        {
            "if": {"properties": {"flood_specific": {"const": True}}},
            "then": {
                "properties": {
                    "water_changes": {
                        "contains": {
                            "enum": ["new_water", "expanded_water", "water_color_or_turbidity_change"]
                        }
                    }
                }
            },
            "else": {
                "properties": {
                    "water_changes": {"maxItems": 1, "items": {"const": "no_visible_water_change"}},
                    "affected_objects": {"maxItems": 0},
                    "spatial_directions": {"maxItems": 0},
                    "spatial_extent": {"const": "not_visible"},
                    "obscured_or_missing_objects": {"maxItems": 0},
                    "visible_structural_damage_objects": {"maxItems": 0},
                }
            },
        }
    ],
    "additionalProperties": False,
}

OUTPUT_SCHEMA: Final[dict[str, Any]] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "FloodChangeCaptioningOutput",
    "type": "object",
    "required": ["status", "module", "module_version", "inference_time_ms"],
    "properties": {
        "status": {"type": "string", "enum": ["success", "error"]},
        "module": {"type": "string", "const": MODULE_NAME},
        "module_version": {"type": "string", "minLength": 1},
        "inference_time_ms": {"type": "number", "minimum": 0},
        "caption": {"type": "string", "minLength": 1},
        "language": {"type": "string", "enum": ["zh", "en"]},
        "word_count": {"type": "integer", "minimum": 1},
        "flood_evidence": FLOOD_EVIDENCE_SCHEMA,
        "quality_warnings": {
            "type": "array",
            "uniqueItems": True,
            "items": {"type": "string", "enum": list(QUALITY_WARNINGS)},
        },
        "evidence_consistency": {"type": "boolean"},
        "model_identity": {
            "type": "object",
            "required": ["base_model_id", "evidence_head_checkpoint_id", "lora_adapter_id"],
            "properties": {
                "base_model_id": {"type": "string", "minLength": 1},
                "evidence_head_checkpoint_id": {"type": "string", "minLength": 1},
                "lora_adapter_id": {"type": "string", "minLength": 1},
            },
            "additionalProperties": False,
        },
        "error": {"type": "string", "minLength": 1},
        "error_type": {"type": "string", "minLength": 1},
    },
    "allOf": [
        {
            "if": {"properties": {"status": {"const": "success"}}, "required": ["status"]},
            "then": {
                "required": [
                    "caption", "language", "word_count", "flood_evidence",
                    "quality_warnings", "evidence_consistency", "model_identity",
                ]
            },
            "else": {"required": ["error", "error_type"]},
        }
    ],
    "additionalProperties": False,
}
