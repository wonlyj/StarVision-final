"""Public object-counting postprocessing behavior."""

from modules.object_counting.src.runtime_postprocessing import (
    suppress_nested_detections,
)


def test_runtime_filter_suppresses_nested_cross_scale_duplicate() -> None:
    detections = [
        {"bbox": [0.20, 0.20, 0.80, 0.80], "confidence": 0.92},
        {"bbox": [0.30, 0.30, 0.70, 0.70], "confidence": 0.84},
        {"bbox": [0.82, 0.20, 0.98, 0.42], "confidence": 0.81},
    ]

    kept = suppress_nested_detections(
        detections,
        containment_threshold=0.8,
    )

    assert kept == [detections[0], detections[2]]
