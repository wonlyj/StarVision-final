from jsonschema import Draft7Validator

from modules.semantic_segmentation.src.module import SemanticSegmentationModule


def test_segmentation_schemas_are_valid_draft7() -> None:
    Draft7Validator.check_schema(SemanticSegmentationModule.input_schema)
    Draft7Validator.check_schema(SemanticSegmentationModule.output_schema)
    assert SemanticSegmentationModule.input_schema["additionalProperties"] is False


def test_segmentation_error_payload_matches_output_schema() -> None:
    Draft7Validator(SemanticSegmentationModule.output_schema).validate({
        "status": "error",
        "module": "semantic_segmentation",
        "module_version": "0.1.0",
        "inference_time_ms": 1.0,
        "error": "missing checkpoint",
        "error_type": "FileNotFoundError",
    })
