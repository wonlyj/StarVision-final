"""Data conversion and dataset tests for object counting."""

from __future__ import annotations

from pathlib import Path
import json

import pytest
import torch
from PIL import Image

from modules.object_counting.src.data import (
    DetectionManifestDataset,
    _rotate_boxes_quarter_turns,
    convert_vrsbench_split,
    detection_collate_fn,
    load_manifest,
    merge_manifests,
    build_class_balanced_sample_weights,
    attach_teacher_targets,
    split_records_by_image,
    validate_teacher_provenance,
)


def _make_fake_vrsbench(root: Path) -> None:
    for split in ("train", "val"):
        image_dir = root / f"Images_{split}"
        annotation_dir = root / f"Annotations_{split}"
        image_dir.mkdir(parents=True)
        annotation_dir.mkdir(parents=True)
        image_name = f"{split}_0001.png"
        Image.new("RGB", (64, 64), color=(20, 80, 120)).save(image_dir / image_name)
        annotation = {
            "image": image_name,
            "caption": "fake remote sensing image",
            "objects": [
                {
                    "obj_cls": "vehicle",
                    "obj_corner": [0.1, 0.1, 0.3, 0.1, 0.3, 0.3, 0.1, 0.3],
                    "flag": False,
                },
                {
                    "obj_cls": "ship",
                    "obj_coord": [0.55, 0.55, 1.2, 0.8],
                    "flag": False,
                },
                {
                    "obj_cls": "vehicle",
                    "obj_coord": [0.1, 0.1, 0.1, 0.1],
                    "flag": False,
                },
            ],
            "qa_pairs": [],
        }
        (annotation_dir / f"{split}_0001.json").write_text(
            json.dumps(annotation),
            encoding="utf-8",
        )


def _make_nested_empty_vrsbench(root: Path) -> None:
    image_dir = root / "Images_train" / "Images_train"
    annotation_dir = root / "Annotations_train" / "Annotations_train"
    image_dir.mkdir(parents=True)
    annotation_dir.mkdir(parents=True)
    Image.new("RGB", (32, 32), color=(80, 80, 80)).save(image_dir / "empty.png")
    annotation = {
        "image": "empty.png",
        "caption": "empty image for robust collate",
        "objects": [
            {
                "obj_cls": "vehicle",
                "obj_coord": [0.1, 0.1, 0.2, 0.2],
                "flag": True,
            }
        ],
        "qa_pairs": [],
    }
    (annotation_dir / "empty.json").write_text(
        json.dumps(annotation),
        encoding="utf-8",
    )


def test_convert_vrsbench_split_and_dataset(tmp_path: Path) -> None:
    dataset_root = tmp_path / "VRSBench"
    _make_fake_vrsbench(dataset_root)
    manifest = tmp_path / "manifest.jsonl"

    result = convert_vrsbench_split(
        dataset_root,
        "train",
        manifest,
        class_names=["vehicle", "ship"],
    )
    records = load_manifest(manifest)

    assert result["records"] == 1
    assert len(records) == 1
    assert records[0]["labels"] == [0, 1]
    assert records[0]["boxes"][1] == [0.55, 0.55, 1.0, 0.8]

    dataset = DetectionManifestDataset(
        records,
        dataset_root=dataset_root,
        input_size=[32, 32],
        class_names=["vehicle", "ship"],
    )
    sample = dataset[0]
    assert sample["image"].shape == (3, 32, 32)
    assert sample["image"].is_contiguous()
    assert sample["target"]["boxes"].shape == (2, 4)
    assert sample["target"]["boxes"].is_contiguous()

    batch = detection_collate_fn([sample])
    assert batch["images"].shape == (1, 3, 32, 32)
    assert batch["images"].is_contiguous()
    assert len(batch["targets"]) == 1


def test_nested_empty_vrsbench_sample_has_stable_tensor_shapes(tmp_path: Path) -> None:
    dataset_root = tmp_path / "VRSBench"
    _make_nested_empty_vrsbench(dataset_root)
    manifest = tmp_path / "empty_manifest.jsonl"

    result = convert_vrsbench_split(
        dataset_root,
        "train",
        manifest,
        class_names=["vehicle"],
    )
    records = load_manifest(manifest)
    dataset = DetectionManifestDataset(
        records,
        dataset_root=dataset_root,
        input_size=[32, 32],
        class_names=["vehicle"],
    )
    sample = dataset[0]
    batch = detection_collate_fn([sample])

    assert result["records"] == 1
    assert sample["target"]["boxes"].shape == (0, 4)
    assert sample["target"]["labels"].shape == (0,)
    assert sample["target"]["scores"].shape == (0,)
    assert sample["target"]["boxes"].is_contiguous()
    assert batch["images"].shape == (1, 3, 32, 32)
    assert batch["targets"][0]["boxes"].shape == (0, 4)


def test_merge_teacher_manifest_marks_soft_labels(tmp_path: Path) -> None:
    hard_manifest = tmp_path / "hard.jsonl"
    teacher_manifest = tmp_path / "teacher.jsonl"
    hard_record = {
        "image": "Images_train/a.png",
        "boxes": [[0.1, 0.1, 0.2, 0.2]],
        "labels": [0],
        "scores": [1.0],
        "is_soft": False,
    }
    teacher_record = {
        "image": "Images_train/a.png",
        "boxes": [[0.3, 0.3, 0.4, 0.4]],
        "labels": [0],
        "scores": [0.8],
    }
    hard_manifest.write_text(json.dumps(hard_record) + "\n", encoding="utf-8")
    teacher_manifest.write_text(json.dumps(teacher_record) + "\n", encoding="utf-8")

    merged = merge_manifests(hard_manifest, teacher_manifest)

    assert len(merged) == 2
    assert merged[0]["is_soft"] is False
    assert merged[1]["is_soft"] is True


def test_attach_teacher_targets_rejects_duplicate_image_keys() -> None:
    hard = [{"image": "Images_train/a.png", "boxes": [], "labels": []}]
    teacher = [
        {"image": "Images_train/a.png", "boxes": [], "labels": [], "scores": []},
        {"image": "Images_train\\a.png", "boxes": [], "labels": [], "scores": []},
    ]

    with pytest.raises(ValueError, match="duplicate image"):
        attach_teacher_targets(hard, teacher, confidence_threshold=0.25)


def test_conversion_discovers_mixed_top_level_and_nested_annotations(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "VRSBench"
    _make_fake_vrsbench(dataset_root)
    nested = dataset_root / "Annotations_train" / "nested"
    nested.mkdir()
    image_name = "train_nested.png"
    Image.new("RGB", (64, 64), color=(40, 90, 130)).save(
        dataset_root / "Images_train" / image_name
    )
    (nested / "train_nested.json").write_text(
        json.dumps({"image": image_name, "objects": []}),
        encoding="utf-8",
    )

    manifest = tmp_path / "mixed.jsonl"
    result = convert_vrsbench_split(
        dataset_root,
        "train",
        manifest,
        class_names=["vehicle"],
    )

    assert result["stats"]["annotation_files"] == 2
    assert len(load_manifest(manifest)) == 2


def test_conversion_collapses_matching_duplicate_image_annotations(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "VRSBench"
    _make_fake_vrsbench(dataset_root)
    annotations = dataset_root / "Annotations_train"
    original = json.loads(
        (annotations / "train_0001.json").read_text(encoding="utf-8")
    )
    duplicate = {**original, "caption": "duplicate source annotation"}
    (annotations / "train_0002.json").write_text(
        json.dumps(duplicate),
        encoding="utf-8",
    )
    manifest = tmp_path / "deduplicated.jsonl"

    result = convert_vrsbench_split(
        dataset_root,
        "train",
        manifest,
        class_names=["vehicle", "ship"],
    )
    records = load_manifest(manifest)

    assert result["records"] == 1
    assert result["stats"]["duplicate_image_groups"] == 1
    assert result["stats"]["duplicate_image_annotations_collapsed"] == 1
    assert records[0]["source_annotations"] == [
        "train_0001.json",
        "train_0002.json",
    ]
    assert all(
        len(digest) == 64 for digest in records[0]["source_annotation_sha256"]
    )


def test_conversion_rejects_conflicting_duplicate_image_annotations(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "VRSBench"
    _make_fake_vrsbench(dataset_root)
    annotations = dataset_root / "Annotations_train"
    conflicting = json.loads(
        (annotations / "train_0001.json").read_text(encoding="utf-8")
    )
    conflicting["objects"][0]["obj_corner"] = [
        0.4, 0.4, 0.6, 0.4, 0.6, 0.6, 0.4, 0.6,
    ]
    (annotations / "train_0002.json").write_text(
        json.dumps(conflicting),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="conflicting annotations for image"):
        convert_vrsbench_split(
            dataset_root,
            "train",
            tmp_path / "conflicting.jsonl",
            class_names=["vehicle", "ship"],
        )


def test_split_records_by_image_is_deterministic_and_grouped() -> None:
    records = [
        {"image": f"Images_train/{index}.png", "is_soft": False}
        for index in range(10)
    ]
    records.extend([
        {"image": "Images_train/2.png", "is_soft": True},
        {"image": "Images_train/7.png", "is_soft": True},
    ])

    first_train, first_dev = split_records_by_image(
        records,
        dev_fraction=0.2,
        seed=42,
    )
    second_train, second_dev = split_records_by_image(
        list(reversed(records)),
        dev_fraction=0.2,
        seed=42,
    )

    first_train_images = {record["image"] for record in first_train}
    first_dev_images = {record["image"] for record in first_dev}
    assert first_train_images.isdisjoint(first_dev_images)
    assert first_dev_images == {record["image"] for record in second_dev}
    assert first_train_images == {record["image"] for record in second_train}
    assert len(first_dev_images) == 2


def test_dynamic_horizontal_flip_keeps_boxes_aligned(tmp_path: Path) -> None:
    image_path = tmp_path / "image.png"
    Image.new("RGB", (32, 32), color=(20, 80, 120)).save(image_path)
    records = [{
        "image": str(image_path),
        "boxes": [[0.1, 0.2, 0.3, 0.4]],
        "labels": [0],
        "scores": [1.0],
    }]
    dataset = DetectionManifestDataset(
        records,
        dataset_root=tmp_path,
        input_size=[32, 32],
        class_names=["vehicle"],
        augmentation={"horizontal_flip_probability": 1.0},
        augmentation_seed=42,
    )

    box = dataset[0]["target"]["boxes"][0]

    assert box.tolist() == pytest.approx([0.7, 0.2, 0.9, 0.4])


@pytest.mark.parametrize(
    ("turns", "expected"),
    [
        (1, [[0.2, 0.7, 0.4, 0.9]]),
        (2, [[0.7, 0.6, 0.9, 0.8]]),
        (3, [[0.6, 0.1, 0.8, 0.3]]),
    ],
)
def test_quarter_turn_box_transform_is_contiguous(
    turns: int,
    expected: list[list[float]],
) -> None:
    boxes = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.float32)

    rotated = _rotate_boxes_quarter_turns(boxes, turns)

    torch.testing.assert_close(rotated, torch.tensor(expected))
    assert rotated.is_contiguous()
    torch.testing.assert_close(
        boxes,
        torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.float32),
    )


def test_class_balancing_upweights_rare_class_images() -> None:
    records = [
        {"image": f"common-{index}.png", "labels": [0]}
        for index in range(4)
    ] + [{"image": "rare.png", "labels": [1]}]

    weights = build_class_balanced_sample_weights(records, num_classes=2)

    assert weights[-1] > weights[0]


def test_teacher_targets_attach_without_duplicating_hard_sample() -> None:
    hard = [{
        "image": "Images_train/a.png",
        "boxes": [[0.1, 0.1, 0.2, 0.2]],
        "labels": [0],
        "scores": [1.0],
    }]
    teacher = [{
        "image": "Images_train/a.png",
        "boxes": [[0.11, 0.1, 0.21, 0.2], [0.5, 0.5, 0.6, 0.6]],
        "labels": [0, 1],
        "scores": [0.9, 0.1],
    }]

    attached, audit = attach_teacher_targets(
        hard,
        teacher,
        confidence_threshold=0.25,
    )

    assert len(attached) == 1
    assert attached[0]["teacher_labels"] == [0]
    assert audit == {
        "hard_images": 1,
        "teacher_images_matched": 1,
        "teacher_boxes_kept": 1,
        "teacher_boxes_filtered": 1,
        "teacher_boxes_unmatched": 0,
    }


def test_teacher_provenance_requires_consistent_identity() -> None:
    provenance = {
        "teacher_name": "LAE-DINO",
        "teacher_version": "v1",
        "teacher_license": "Apache-2.0",
        "checkpoint_sha256": "a" * 64,
    }

    result = validate_teacher_provenance([
        {"image": "a.png", "teacher": provenance},
        {"image": "b.png", "teacher": dict(provenance)},
    ])

    assert result["teacher_name"] == "LAE-DINO"
