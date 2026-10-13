"""Read-only, reproducible augmentation tests."""

from pathlib import Path
import hashlib

import pytest
from PIL import Image

from modules.visual_grounding.src.augmentation import (
    create_offline_augmentations,
    rewrite_spatial_expression,
    transform_bbox,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_geometry_transforms_bbox_and_direction_text_together() -> None:
    assert transform_bbox([0.1, 0.2, 0.4, 0.6], "horizontal_flip") == [
        0.6,
        0.2,
        0.9,
        0.6,
    ]
    rewritten, safe = rewrite_spatial_expression(
        "the vehicle on the upper left side",
        "horizontal_flip",
    )
    assert safe is True
    assert rewritten == "the vehicle on the upper right side"
    rotated, safe = rewrite_spatial_expression(
        "the vehicle in the upper left corner",
        "rotate_180",
    )
    assert safe is True
    assert rotated == "the vehicle in the lower right corner"


def test_offline_augmentation_keeps_source_dataset_read_only(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "dataset"
    source = dataset_root / "Images_train" / "scene.png"
    source.parent.mkdir(parents=True)
    Image.new("RGB", (32, 24), color=(90, 120, 150)).save(source)
    before = _sha256(source)
    records = [{
        "sample_id": "train:scene:1",
        "image": "Images_train/scene.png",
        "referring_expression": "the vehicle on the left",
        "bbox": [0.1, 0.2, 0.3, 0.5],
        "is_unique_target": False,
        "object_class": "vehicle",
    }]

    augmented = create_offline_augmentations(
        records,
        dataset_root=dataset_root,
        output_root=tmp_path / "generated",
        transforms=["photometric", "horizontal_flip", "scale_125"],
        seed=42,
    )

    assert _sha256(source) == before
    assert len(augmented) == 3
    assert all(Path(record["generated_image_path"]).is_file() for record in augmented)
    flipped = next(
        record for record in augmented
        if record["augmentation"] == "horizontal_flip"
    )
    assert flipped["bbox"] == [0.7, 0.2, 0.9, 0.5]
    assert "right" in flipped["referring_expression"]
    assert all(record["source_image"] == records[0]["image"] for record in augmented)


def test_unreviewed_right_angle_rotation_fails_explicitly(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "dataset"
    source = dataset_root / "scene.png"
    dataset_root.mkdir()
    Image.new("RGB", (8, 8), color="white").save(source)
    with pytest.raises(ValueError, match="direction vocabulary audit"):
        create_offline_augmentations(
            [{
                "sample_id": "sample",
                "image": "scene.png",
                "referring_expression": "object at the top",
                "bbox": [0.1, 0.1, 0.2, 0.2],
                "is_unique_target": True,
            }],
            dataset_root=dataset_root,
            output_root=tmp_path / "generated",
            transforms=["rotate_90"],
            seed=42,
        )
