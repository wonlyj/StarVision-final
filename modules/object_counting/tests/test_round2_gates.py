"""Round-2 command gate tests."""

from pathlib import Path
import hashlib
import json

from modules.object_counting.scripts.evaluate import main as evaluate_main
from modules.object_counting.scripts.train import main as train_main


MODULE_ROOT = Path(__file__).resolve().parents[1]


def test_calibration_requires_fixed_manifest() -> None:
    assert evaluate_main(["--calibrate-thresholds", "--dry-run"]) == 2


def test_distillation_gate_binds_teacher_manifest_sha(tmp_path: Path) -> None:
    teacher_manifest = tmp_path / "teacher.jsonl"
    teacher_manifest.write_text("{}\n", encoding="utf-8")
    digest = hashlib.sha256(teacher_manifest.read_bytes()).hexdigest()
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({
        "provenance": {
            "teacher_name": "LAE-DINO",
            "teacher_version": "v1",
            "checkpoint_sha256": "a" * 64,
        },
        "resources": {"images": 1},
        "metrics": {"accuracy": 0.5},
        "student_metrics": {"accuracy": 0.4},
        "teacher_manifest_sha256": digest,
        "gate": {
            "passed": True,
            "teacher_better_than_student": True,
            "resource_evidence_complete": True,
        },
    }), encoding="utf-8")

    result = train_main([
        "--config",
        str(MODULE_ROOT / "configs" / "round2_distillation.yaml"),
        "--mode",
        "distillation",
        "--teacher-pseudo-manifest",
        str(teacher_manifest),
        "--teacher-audit-json",
        str(audit),
        "--dry-run",
    ])

    assert result == 0
