from pathlib import Path

import json

from PIL import Image

from modules.scene_classification.src.data import (
    build_nwpu_manifests,
    compute_split_counts,
    load_manifest,
    validate_nwpu_image_contract,
)


def _build_tiny_nwpu(root: Path) -> None:
    for class_name, color in (("airport", (10, 20, 30)), ("forest", (30, 80, 20))):
        class_dir = root / class_name
        class_dir.mkdir(parents=True)
        for index in range(10):
            varied = ((color[0] + index) % 256, color[1], color[2])
            Image.new("RGB", (16, 16), color=varied).save(
                class_dir / f"{class_name}_{index:03d}.png"
            )


def test_nwpu_manifest_is_stratified_deterministic_and_relative(tmp_path: Path) -> None:
    data_root = tmp_path / "NWPU-RESISC45"
    _build_tiny_nwpu(data_root)

    first = build_nwpu_manifests(
        data_root,
        tmp_path / "first",
        train_ratio=0.6,
        val_ratio=0.2,
        seed=17,
        strict_contract=False,
    )
    second = build_nwpu_manifests(
        data_root,
        tmp_path / "second",
        train_ratio=0.6,
        val_ratio=0.2,
        seed=17,
        strict_contract=False,
    )

    first_rows = {
        split: load_manifest(path) for split, path in first.items()
        if split in {"train", "val", "test"}
    }
    second_rows = {
        split: load_manifest(path) for split, path in second.items()
        if split in {"train", "val", "test"}
    }
    assert first_rows == second_rows
    assert {split: len(rows) for split, rows in first_rows.items()} == {
        "train": 12,
        "val": 4,
        "test": 4,
    }
    for split, rows in first_rows.items():
        assert {row["label"] for row in rows} == {"airport", "forest"}
        assert all(row["split"] == split for row in rows)
        assert all(not Path(row["image"]).is_absolute() for row in rows)


def test_nwpu_manifest_refuses_unbalanced_classes(tmp_path: Path) -> None:
    data_root = tmp_path / "NWPU-RESISC45"
    _build_tiny_nwpu(data_root)
    (data_root / "forest" / "forest_009.png").unlink()

    try:
        build_nwpu_manifests(data_root, tmp_path / "out", strict_contract=False)
    except ValueError as error:
        assert "balanced" in str(error).lower()
    else:
        raise AssertionError("unbalanced NWPU directory must be rejected")


def test_official_700_images_split_without_float_truncation() -> None:
    assert compute_split_counts(700, train_ratio=0.7, val_ratio=0.1) == (
        490,
        70,
        140,
    )


def test_strict_contract_refuses_non_official_class_tree(tmp_path: Path) -> None:
    data_root = tmp_path / "NWPU-RESISC45"
    _build_tiny_nwpu(data_root)
    try:
        build_nwpu_manifests(data_root, tmp_path / "out")
    except ValueError as error:
        assert "official 45 classes" in str(error)
    else:
        raise AssertionError("strict NWPU contract must reject a partial class tree")


def test_duplicate_content_is_kept_in_one_split_and_disclosed(tmp_path: Path) -> None:
    """Official duplicates must not leak across train, val, and test."""
    data_root = tmp_path / "NWPU-RESISC45"
    _build_tiny_nwpu(data_root)
    source = data_root / "airport" / "airport_000.png"
    duplicate = data_root / "airport" / "airport_001.png"
    duplicate.write_bytes(source.read_bytes())
    outputs = build_nwpu_manifests(
        data_root,
        tmp_path / "out",
        train_ratio=0.6,
        val_ratio=0.2,
        strict_contract=False,
    )
    locations = {}
    for split in ("train", "val", "test"):
        for row in load_manifest(outputs[split]):
            if row["image"] in {"airport/airport_000.png", "airport/airport_001.png"}:
                locations[row["image"]] = split
                assert row["duplicate_group_size"] == 2
    assert len(set(locations.values())) == 1
    identity = json.loads(outputs["identity"].read_text(encoding="utf-8"))
    assert identity["duplicate_content_count"] == 1
    assert len(identity["duplicate_groups"]) == 1


def test_official_image_contract_rejects_non_rgb_mode() -> None:
    """Strict auditing must not silently convert grayscale inputs to RGB."""
    try:
        validate_nwpu_image_contract(
            width=256,
            height=256,
            mode="L",
            image_path="gray.png",
        )
    except ValueError as error:
        assert "native RGB" in str(error)
    else:
        raise AssertionError("strict NWPU audit must reject non-RGB source images")
