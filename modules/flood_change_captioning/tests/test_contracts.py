from copy import deepcopy

import jsonschema
import pytest

from modules.flood_change_captioning.src.contracts import (
    FLOOD_EVIDENCE_SCHEMA,
    INPUT_SCHEMA,
    NO_CLEAR_FLOOD_CAPTIONS,
    OUTPUT_SCHEMA,
)


def _success_output() -> dict:
    return {
        "status": "success",
        "module": "flood_change_captioning",
        "module_version": "0.1.0",
        "inference_time_ms": 1.0,
        "caption": "No clear flood-related change is visible.",
        "language": "en",
        "word_count": 7,
        "flood_evidence": {
            "flood_specific": False,
            "water_changes": ["no_visible_water_change"],
            "affected_objects": [],
            "spatial_directions": [],
            "spatial_extent": "not_visible",
            "obscured_or_missing_objects": [],
            "visible_structural_damage_objects": [],
            "confidence": 0.8,
        },
        "quality_warnings": [
            "no_visible_flood_change",
            "change_evidence_not_flood_specific",
        ],
        "evidence_consistency": True,
        "model_identity": {
            "base_model_id": "qwen2-vl",
            "evidence_head_checkpoint_id": "head-123",
            "lora_adapter_id": "lora-123",
        },
    }


def test_contracts_are_draft7_valid_and_conservative_captions_are_fixed():
    jsonschema.Draft7Validator.check_schema(INPUT_SCHEMA)
    jsonschema.Draft7Validator.check_schema(OUTPUT_SCHEMA)

    assert NO_CLEAR_FLOOD_CAPTIONS == {
        "en": "No clear flood-related change is visible.",
        "zh": "未观察到明确的洪灾相关变化。",
    }


def test_success_output_requires_flood_gate_and_visible_damage_fields():
    validator = jsonschema.Draft7Validator(OUTPUT_SCHEMA)
    output = _success_output()

    assert not list(validator.iter_errors(output))

    for field in ("flood_specific", "visible_structural_damage_objects"):
        invalid = deepcopy(output)
        del invalid["flood_evidence"][field]
        assert any("'%s' is a required property" % field in error.message for error in validator.iter_errors(invalid))


@pytest.mark.parametrize(
    "warning",
    [
        "possible_cloud_or_shadow_change",
        "possible_seasonal_or_illumination_change",
        "suspected_pair_misalignment",
        "change_evidence_not_flood_specific",
    ],
)
def test_quality_warning_values_are_public_contract(warning: str):
    output = _success_output()
    output["quality_warnings"] = [warning]

    assert jsonschema.Draft7Validator(OUTPUT_SCHEMA).is_valid(output)


def test_schema_rejects_undeclared_input_and_output_fields():
    invalid_input = {
        "image_t1": "before.png",
        "image_t2": "after.png",
        "_change_detection_result": {},
    }
    assert not jsonschema.Draft7Validator(INPUT_SCHEMA).is_valid(invalid_input)

    invalid_output = _success_output()
    invalid_output["construction_change"] = True
    assert not jsonschema.Draft7Validator(OUTPUT_SCHEMA).is_valid(invalid_output)


def test_flood_evidence_schema_exposes_no_internal_construction_field():
    assert "construction_change" not in FLOOD_EVIDENCE_SCHEMA["properties"]
