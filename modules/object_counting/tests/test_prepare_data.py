"""Teacher data preparation tests."""

from pathlib import Path
import json

import pytest

from modules.object_counting.scripts.prepare_data import (
    import_external_teacher_manifest,
    main as prepare_data_main,
    validate_preparation_contract,
)


def test_external_teacher_import_writes_provenance_and_resources(
    tmp_path: Path,
) -> None:
    source = tmp_path / "raw.jsonl"
    output = tmp_path / "teacher.jsonl"
    checkpoint = tmp_path / "teacher.pth"
    resources = tmp_path / "resources.json"
    class_map = tmp_path / "class_map.json"
    source.write_text(json.dumps({
        "image": "a.png",
        "boxes": [[0.1, 0.1, 0.2, 0.2]],
        "labels": [0],
        "scores": [0.9],
    }) + "\n", encoding="utf-8")
    checkpoint.write_bytes(b"open-source-teacher-checkpoint")
    resources.write_text(json.dumps({
        "inference_seconds": 1.2,
        "images": 1,
        "peak_cuda_memory_mb": 256.0,
    }), encoding="utf-8")
    class_map.write_text(json.dumps({"0": "ship"}), encoding="utf-8")

    result = import_external_teacher_manifest(
        source_manifest=source,
        output_manifest=output,
        teacher_checkpoint=str(checkpoint),
        teacher_name="OrientedFormer",
        teacher_version="v1",
        teacher_license="Apache-2.0",
        teacher_resource_metadata=str(resources),
        teacher_class_map=str(class_map),
        class_names=["vehicle", "ship"],
    )

    record = json.loads(output.read_text(encoding="utf-8"))
    metadata = json.loads(
        output.with_suffix(".jsonl.metadata.json").read_text(encoding="utf-8")
    )
    assert result["records"] == 1
    assert record["teacher"]["teacher_name"] == "OrientedFormer"
    assert record["labels"] == [1]
    assert len(record["teacher"]["checkpoint_sha256"]) == 64
    assert metadata["peak_cuda_memory_mb"] == 256.0


def test_prepare_rejects_existing_manifest_with_duplicate_image_keys(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "prepared"
    manifest = output_dir / "manifests" / "vrsbench_train_detection.jsonl"
    manifest.parent.mkdir(parents=True)
    rows = [
        {
            "sample_id": f"sample-{index}",
            "image": "Images_train/shared.png",
            "boxes": [],
            "labels": [],
            "scores": [],
        }
        for index in range(2)
    ]
    manifest.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    exit_code = prepare_data_main([
        "--data-root",
        str(tmp_path / "VRSBench"),
        "--output-dir",
        str(output_dir),
        "--split",
        "train",
    ])

    assert exit_code == 2


def test_preparation_contract_rejects_unexpected_source_count(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "immutable-manifest.json"
    manifest.write_text(json.dumps({
        "data_integrity_policy": {
            "expected_source_annotations": {"train": 2, "val": 1},
            "expected_prepared_manifest_rows": {"train": 1, "val": 1},
            "approved_matching_duplicate_groups": [],
        }
    }), encoding="utf-8")
    payload = {
        "manifests": [
            {
                "split": "train",
                "stats": {"annotation_files": 3},
                "manifest_audit": {"manifest_rows": 1},
                "duplicate_image_groups": [],
            },
            {
                "split": "val",
                "stats": {"annotation_files": 1},
                "manifest_audit": {"manifest_rows": 1},
                "duplicate_image_groups": [],
            },
        ]
    }

    with pytest.raises(ValueError, match="train source annotation count mismatch"):
        validate_preparation_contract(payload, manifest)


def test_preparation_contract_rejects_unapproved_duplicate_group(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "immutable-manifest.json"
    manifest.write_text(json.dumps({
        "data_integrity_policy": {
            "expected_source_annotations": {"train": 2, "val": 1},
            "expected_prepared_manifest_rows": {"train": 1, "val": 1},
            "approved_matching_duplicate_groups": [],
        }
    }), encoding="utf-8")
    payload = {
        "manifests": [
            {
                "split": "train",
                "stats": {"annotation_files": 2},
                "manifest_audit": {"manifest_rows": 1},
                "duplicate_image_groups": [{"image": "unexpected.png"}],
            },
            {
                "split": "val",
                "stats": {"annotation_files": 1},
                "manifest_audit": {"manifest_rows": 1},
                "duplicate_image_groups": [],
            },
        ]
    }

    with pytest.raises(ValueError, match="differ from the approved contract"):
        validate_preparation_contract(payload, manifest)


def test_prepare_writes_failure_audit_when_integrity_contract_fails(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "prepared"
    manifest_dir = output_dir / "manifests"
    manifest_dir.mkdir(parents=True)
    for split in ("train", "val"):
        row = {
            "sample_id": split,
            "image": f"Images_{split}/{split}.png",
            "boxes": [],
            "labels": [],
            "scores": [],
        }
        (manifest_dir / f"vrsbench_{split}_detection.jsonl").write_text(
            json.dumps(row) + "\n",
            encoding="utf-8",
        )
    contract = tmp_path / "immutable-manifest.json"
    contract.write_text(json.dumps({
        "data_integrity_policy": {
            "expected_source_annotations": {"train": 1, "val": 1},
            "expected_prepared_manifest_rows": {"train": 1, "val": 1},
            "approved_matching_duplicate_groups": [],
        }
    }), encoding="utf-8")
    audit = tmp_path / "manifest_audit.json"

    exit_code = prepare_data_main([
        "--data-root",
        str(tmp_path / "VRSBench"),
        "--output-dir",
        str(output_dir),
        "--split",
        "all",
        "--integrity-manifest",
        str(contract),
        "--audit-output",
        str(audit),
    ])

    evidence = json.loads(audit.read_text(encoding="utf-8"))
    assert exit_code == 2
    assert evidence["integrity_validation"]["status"] == "fail"
    assert (
        "source annotation count mismatch"
        in evidence["integrity_validation"]["error"]
    )
