import json
import hashlib
from pathlib import Path

import numpy as np
import pytest

from modules.change_detection.scripts import audit_data
from modules.change_detection.scripts.audit_data import audit_splits
from modules.change_detection.scripts.audit_teacher import audit_teacher


def _write_ppm(path: Path, value: int) -> None:
    path.write_bytes(b"P6\n2 2\n255\n" + bytes([value, value, value]) * 4)


def _write_mask(path: Path, values: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(values.astype(np.uint8), mode="L").save(path)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _sample(tmp_path: Path, sample_id: str, image_value: int) -> dict[str, str]:
    before = tmp_path / f"{sample_id}-a.ppm"
    after = tmp_path / f"{sample_id}-b.ppm"
    mask = tmp_path / f"{sample_id}-mask.png"
    _write_ppm(before, image_value)
    _write_ppm(after, image_value + 1)
    _write_mask(mask, np.array([[0, 128], [255, 0]], dtype=np.uint8))
    return {
        "id": sample_id,
        "image_t1": str(before),
        "image_t2": str(after),
        "mask": str(mask),
    }


def test_data_audit_reports_binary_label_contract(tmp_path):
    manifests = {}
    for index, split in enumerate(("train", "val", "test"), 1):
        manifest = tmp_path / f"{split}.jsonl"
        _write_jsonl(manifest, [_sample(tmp_path, split, index * 10)])
        manifests[split] = manifest

    report = audit_splits(manifests)

    assert report["status"] == "pass"
    assert report["splits"]["train"]["samples"] == 1
    assert report["splits"]["train"]["raw_label_pixels"] == {
        "0": 2,
        "128": 1,
        "255": 1,
    }


def test_data_audit_rejects_split_id_leakage(tmp_path):
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    row = _sample(tmp_path, "same", 10)
    _write_jsonl(train, [row])
    _write_jsonl(val, [row])

    with pytest.raises(ValueError, match="split ID leakage.*same"):
        audit_splits({"train": train, "val": val})


def test_approved_split_exclusions_remove_train_duplicates_only(tmp_path):
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    test = tmp_path / "test.jsonl"
    report_path = tmp_path / "split-exclusions.json"
    keep = _sample(tmp_path, "train_keep", 10)
    shared = _sample(tmp_path, "shared_content", 20)
    train_duplicate = {**shared, "id": "train_duplicate"}
    test_reference = {**shared, "id": "test_reference"}
    _write_jsonl(train, [keep, train_duplicate])
    _write_jsonl(val, [_sample(tmp_path, "val", 30)])
    _write_jsonl(test, [test_reference])
    val_before = val.read_bytes()
    test_before = test.read_bytes()

    report = audit_data.apply_approved_train_exclusions(
        {"train": train, "val": val, "test": test},
        [{
            "train_id": "train_duplicate",
            "protected_split": "test",
            "protected_id": "test_reference",
            "content_sha256": audit_data._row_content_identity(shared),
        }],
        report_path,
    )

    remaining = [json.loads(line) for line in train.read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in remaining] == ["train_keep"]
    assert val.read_bytes() == val_before
    assert test.read_bytes() == test_before
    assert report["removed_train_samples"] == 1
    assert report["exclusions"][0]["train_id"] == "train_duplicate"
    assert report_path.is_file()
    assert audit_splits({"train": train, "val": val, "test": test})["status"] == "pass"


def test_approved_split_exclusion_rejects_content_mismatch(tmp_path):
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    test = tmp_path / "test.jsonl"
    _write_jsonl(val, [_sample(tmp_path, "val", 20)])
    train_row = _sample(tmp_path, "train_duplicate", 10)
    _write_jsonl(train, [train_row])
    _write_jsonl(test, [_sample(tmp_path, "test_reference", 30)])

    with pytest.raises(ValueError, match="approved split exclusion content mismatch"):
        audit_data.apply_approved_train_exclusions(
            {"train": train, "val": val, "test": test},
            [{
                "train_id": "train_duplicate",
                "protected_split": "test",
                "protected_id": "test_reference",
                "content_sha256": audit_data._row_content_identity(train_row),
            }],
            tmp_path / "split-exclusions.json",
        )


def test_approved_split_exclusion_rejects_equal_but_unapproved_content(tmp_path):
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    test = tmp_path / "test.jsonl"
    approved_content = _sample(tmp_path, "approved_content", 10)
    changed_content = _sample(tmp_path, "changed_content", 20)
    train_duplicate = {**changed_content, "id": "train_duplicate"}
    test_reference = {**changed_content, "id": "test_reference"}
    _write_jsonl(train, [train_duplicate])
    _write_jsonl(val, [_sample(tmp_path, "val", 30)])
    _write_jsonl(test, [test_reference])

    with pytest.raises(ValueError, match="approved content SHA256 mismatch"):
        audit_data.apply_approved_train_exclusions(
            {"train": train, "val": val, "test": test},
            [{
                "train_id": "train_duplicate",
                "protected_split": "test",
                "protected_id": "test_reference",
                "content_sha256": audit_data._row_content_identity(approved_content),
            }],
            tmp_path / "split-exclusions.json",
        )


def test_teacher_audit_collapses_three_classes_and_reports_global_metrics(tmp_path):
    reference_mask = tmp_path / "mask.png"
    _write_mask(reference_mask, np.array([[0, 128], [255, 0]], dtype=np.uint8))
    references = tmp_path / "references.jsonl"
    _write_jsonl(references, [{"id": "sample", "mask": str(reference_mask)}])
    logits = np.array(
        [
            [[5.0, 0.0], [0.0, 5.0]],
            [[0.0, 5.0], [0.0, 0.0]],
            [[0.0, 0.0], [5.0, 0.0]],
        ],
        dtype=np.float32,
    )
    logits_path = tmp_path / "sample.npy"
    np.save(logits_path, logits)
    teacher_manifest = tmp_path / "teacher.jsonl"
    _write_jsonl(
        teacher_manifest,
        [{
            "id": "sample",
            "teacher_logits": str(logits_path),
            "output_kind": "raw_logits",
            "teacher_checkpoint_sha256": "checkpoint-hash",
            "sha256": hashlib.sha256(logits_path.read_bytes()).hexdigest(),
        }],
    )

    report = audit_teacher(teacher_manifest, references)

    assert report["status"] == "pass"
    assert report["coverage"] == 1.0
    assert report["metrics"]["f1_change"] == 1.0
    assert report["teacher_class_pixels"] == {
        "background": 2,
        "road": 1,
        "building": 1,
    }


def test_teacher_audit_rejects_pseudo_logits_manifest(tmp_path):
    mask = tmp_path / "mask.png"
    _write_mask(mask, np.array([[0]], dtype=np.uint8))
    references = tmp_path / "references.jsonl"
    _write_jsonl(references, [{"id": "sample", "mask": str(mask)}])
    logits_path = tmp_path / "sample.npy"
    np.save(logits_path, np.zeros((3, 1, 1), dtype=np.float32))
    teacher_manifest = tmp_path / "teacher.jsonl"
    _write_jsonl(
        teacher_manifest,
        [{"id": "sample", "teacher_logits": str(logits_path)}],
    )

    with pytest.raises(ValueError, match="output_kind=raw_logits"):
        audit_teacher(teacher_manifest, references)


def test_teacher_audit_rejects_changed_logits_file(tmp_path):
    mask = tmp_path / "mask.png"
    _write_mask(mask, np.array([[0, 255]], dtype=np.uint8))
    references = tmp_path / "references.jsonl"
    _write_jsonl(references, [{"id": "sample", "mask": str(mask)}])
    logits_path = tmp_path / "sample.npy"
    np.save(logits_path, np.zeros((3, 1, 2), dtype=np.float32))
    teacher_manifest = tmp_path / "teacher.jsonl"
    _write_jsonl(
        teacher_manifest,
        [{
            "id": "sample",
            "teacher_logits": str(logits_path),
            "output_kind": "raw_logits",
            "teacher_checkpoint_sha256": "checkpoint-hash",
            "sha256": "0" * 64,
        }],
    )

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        audit_teacher(teacher_manifest, references)
