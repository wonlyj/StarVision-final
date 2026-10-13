"""Teacher audit tests."""

import pytest

from modules.object_counting.scripts.audit_teacher import audit_teacher_records


def test_teacher_audit_reports_count_and_detection_quality() -> None:
    hard = [{
        "image": "a.png",
        "boxes": [[0.1, 0.1, 0.3, 0.3]],
        "labels": [0],
    }]
    teacher = [{
        "image": "a.png",
        "boxes": [[0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.8, 0.8]],
        "labels": [0, 0],
        "scores": [0.9, 0.8],
        "teacher": {
            "teacher_name": "LAE-DINO",
            "teacher_version": "v1",
            "teacher_license": "Apache-2.0",
            "checkpoint_sha256": "a" * 64,
        },
    }]

    result = audit_teacher_records(
        hard,
        teacher,
        confidence_threshold=0.25,
        iou_threshold=0.5,
        student_metrics={"accuracy": 0.0, "mae": 2.0, "rmse": 2.0},
        teacher_resources={
            "inference_seconds": 1.0,
            "images": 1,
            "peak_cuda_memory_mb": 100.0,
            "teacher_name": "LAE-DINO",
            "teacher_version": "v1",
            "checkpoint_sha256": "a" * 64,
        },
    )

    assert result["image_coverage"] == 1.0
    assert result["metrics"]["accuracy"] == 0.0
    assert result["metrics"]["mae"] == 1.0
    assert result["metrics"]["precision"] == 0.5
    assert result["gate"]["passed"] is True


def test_teacher_audit_rejects_duplicate_teacher_images() -> None:
    hard = [{"image": "a.png", "boxes": [], "labels": []}]
    teacher_record = {
        "image": "a.png",
        "boxes": [],
        "labels": [],
        "scores": [],
        "teacher": {
            "teacher_name": "LAE-DINO",
            "teacher_version": "v1",
            "teacher_license": "Apache-2.0",
            "checkpoint_sha256": "a" * 64,
        },
    }

    with pytest.raises(ValueError, match="duplicate image"):
        audit_teacher_records(
            hard,
            [teacher_record, dict(teacher_record)],
            confidence_threshold=0.25,
            iou_threshold=0.5,
        )
