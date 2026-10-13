from pathlib import Path

import numpy as np
import torch
from PIL import Image

from modules.semantic_segmentation.src.data import (
    ISPRS_PALETTE,
    build_potsdam_manifests,
    legacy_logcan_starts,
    load_manifest,
    rgb_mask_to_index,
)
from modules.semantic_segmentation.src.training import (
    build_segmentation_model,
    evaluate_source_tiles,
    source_tile_ownership,
)


def test_legacy_windows_preserve_logcan_border_duplicates() -> None:
    assert legacy_logcan_starts(10, patch_size=4, stride=3) == [0, 3, 6, 6]
    ownership = source_tile_ownership([0, 3, 6, 6], patch_size=4, source_length=10)
    assert ownership == {
        0: (0, 3, 0, 3),
        3: (3, 6, 0, 3),
        6: (6, 10, 0, 4),
    }


def test_palette_conversion_rejects_unknown_colors() -> None:
    colors = np.array([[ISPRS_PALETTE[0], ISPRS_PALETTE[1]]], dtype=np.uint8)
    assert rgb_mask_to_index(colors).tolist() == [[0, 1]]
    colors[0, 1] = (1, 2, 3)
    try:
        rgb_mask_to_index(colors)
    except ValueError as error:
        assert "unknown" in str(error).lower()
    else:
        raise AssertionError("unknown label color must be rejected")


def _build_processed_tile(root: Path, tile_id: str) -> None:
    images = root / "train" / "images_1024"
    masks = root / "train" / "masks_1024"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    starts = legacy_logcan_starts(10, patch_size=4, stride=3)
    for index in range(len(starts) ** 2):
        Image.new("RGB", (4, 4), color=(20, 30, 40)).save(
            images / f"top_potsdam_{tile_id}_RGB_{index}.tif"
        )
        Image.new("RGB", (4, 4), color=(1, 2, 3)).save(
            masks / f"top_potsdam_{tile_id}_RGB_{index}.png"
        )


def test_potsdam_repair_is_overlay_and_validation_is_grouped_by_tile(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    labels = tmp_path / "labels"
    labels.mkdir()
    for tile_id, color in (("4_12", ISPRS_PALETTE[1]), ("5_10", ISPRS_PALETTE[2])):
        _build_processed_tile(processed, tile_id)
        Image.new("RGB", (10, 10), color=color).save(
            labels / f"top_potsdam_{tile_id}_label.tif"
        )

    prepared = tmp_path / "prepared"
    paths = build_potsdam_manifests(
        processed,
        labels,
        prepared,
        repair_tiles=["4_12", "5_10"],
        val_tiles=["5_10"],
        patch_size=4,
        stride=3,
    )
    train = load_manifest(paths["train"])
    val = load_manifest(paths["val"])

    assert {row["source_tile"] for row in train} == {"4_12"}
    assert {row["source_tile"] for row in val} == {"5_10"}
    assert len(train) == len(val) == 16
    assert all(row["mask_source"] == "repaired_overlay" for row in train + val)
    assert all((prepared / row["mask"]).is_file() for row in train + val)
    original = processed / "train" / "masks_1024" / "top_potsdam_4_12_RGB_0.png"
    assert np.asarray(Image.open(original))[0, 0].tolist() == [1, 2, 3]
    repaired = prepared / train[0]["mask"]
    assert set(map(tuple, np.asarray(Image.open(repaired)).reshape(-1, 3))) <= set(ISPRS_PALETTE)
    assert {"image_sha256", "mask_sha256", "window", "preprocessing_id"} <= set(train[0])

    model = build_segmentation_model(width=4, decoder_channels=8)
    metrics = evaluate_source_tiles(
        model,
        val,
        processed_root=processed,
        prepared_root=prepared,
        device=torch.device("cpu"),
        precision="fp32",
    )
    assert metrics["evaluation_unit"] == "reconstructed_source_tile"
    assert metrics["evaluated_source_tiles"] == 1
    assert metrics["per_source_tile"]["5_10"]["unique_windows"] == 9
