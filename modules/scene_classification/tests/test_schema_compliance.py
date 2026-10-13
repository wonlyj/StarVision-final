from jsonschema import Draft7Validator

from modules.scene_classification.src.module import SceneClassificationModule


def test_scene_schemas_are_valid_draft7() -> None:
    Draft7Validator.check_schema(SceneClassificationModule.input_schema)
    Draft7Validator.check_schema(SceneClassificationModule.output_schema)
    assert SceneClassificationModule.input_schema["additionalProperties"] is False


def test_scene_error_payload_matches_output_schema() -> None:
    Draft7Validator(SceneClassificationModule.output_schema).validate({
        "status": "error",
        "module": "scene_classification",
        "module_version": "0.1.0",
        "inference_time_ms": 1.0,
        "error": "missing checkpoint",
        "error_type": "FileNotFoundError",
    })
