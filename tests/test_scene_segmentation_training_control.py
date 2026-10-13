from pathlib import Path
import json

import pytest
import torch
from PIL import Image

from modules.semantic_segmentation.src.data import (
    ISPRS_PALETTE,
    build_pre_repaired_potsdam_manifests,
    load_manifest,
)
from modules.scene_classification.scripts.evaluate import main as evaluate_scene
from modules.semantic_segmentation.scripts.evaluate import main as evaluate_segmentation
from shared.eo_encoder import (
    LightweightEOEncoder,
    SegFormerEOEncoder,
    configure_encoder_trainability,
    set_encoder_training_mode,
)
from shared.qwen_eo_heads import (
    QwenSceneTokenHead,
    QwenSegmentationTokenHead,
    save_qwen_head_checkpoint,
)
from shared.qwen_eo_training import (
    export_qwen_feature_cache,
    load_cached_qwen_feature,
)
from shared.training_checkpoint import (
    canonical_run_identity,
    load_training_checkpoint,
    save_training_checkpoint,
)


def test_encoder_trainability_modes_are_explicit() -> None:
    encoder = LightweightEOEncoder(width=4)

    configure_encoder_trainability(encoder, "frozen")
    assert not any(parameter.requires_grad for parameter in encoder.parameters())

    configure_encoder_trainability(encoder, "last_stage")
    assert any(parameter.requires_grad for parameter in encoder.stage4.parameters())
    assert not any(parameter.requires_grad for parameter in encoder.stage3.parameters())

    configure_encoder_trainability(encoder, "full")
    assert all(parameter.requires_grad for parameter in encoder.parameters())


def test_encoder_training_mode_keeps_frozen_stages_in_eval() -> None:
    encoder = LightweightEOEncoder(width=4)
    configure_encoder_trainability(encoder, "frozen")
    set_encoder_training_mode(encoder, True)
    assert not encoder.training

    configure_encoder_trainability(encoder, "last_stage")
    set_encoder_training_mode(encoder, True)
    assert not encoder.training
    assert not encoder.stage3.training
    assert encoder.stage4.training


def test_segformer_last_stage_matches_installed_transformers_layout() -> None:
    encoder = SegFormerEOEncoder()
    configure_encoder_trainability(encoder, "last_stage")
    if hasattr(encoder.model, "stages"):
        assert not any(
            parameter.requires_grad for parameter in encoder.model.stages[-2].parameters()
        )
        assert any(
            parameter.requires_grad for parameter in encoder.model.stages[-1].parameters()
        )


def test_checkpoint_resume_rejects_different_run_identity(tmp_path: Path) -> None:
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    checkpoint = tmp_path / "last_checkpoint.pth"
    identity = canonical_run_identity({"task": "scene", "split_seed": 3407})
    save_training_checkpoint(
        checkpoint,
        epoch=2,
        model=model,
        optimizer=optimizer,
        scaler=None,
        best_metric=0.5,
        history=[{"epoch": 1}, {"epoch": 2}],
        run_identity=identity,
    )

    restored = torch.nn.Linear(3, 2)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    payload = load_training_checkpoint(
        checkpoint,
        model=restored,
        optimizer=restored_optimizer,
        scaler=None,
        expected_run_identity=identity,
    )
    assert payload["epoch"] == 2
    assert payload["history"][-1]["epoch"] == 2

    with pytest.raises(ValueError, match="identity"):
        load_training_checkpoint(
            checkpoint,
            model=restored,
            optimizer=restored_optimizer,
            scaler=None,
            expected_run_identity="different",
        )


def test_pre_repaired_p0_manifest_keeps_source_tiles_isolated(tmp_path: Path) -> None:
    image_dir = tmp_path / "POTSDAM" / "train" / "images_1024"
    mask_dir = tmp_path / "POTSDAM" / "train" / "masks_1024"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    for tile_index, tile in enumerate(("1_1", "2_2")):
        for patch_index in range(4):
            stem = f"top_potsdam_{tile}_RGB_{patch_index}"
            Image.new("RGB", (4, 4), (20, 30, 40)).save(image_dir / f"{stem}.tif")
            Image.new("RGB", (4, 4), ISPRS_PALETTE[tile_index]).save(
                mask_dir / f"{stem}.png"
            )
    outputs = build_pre_repaired_potsdam_manifests(
        tmp_path / "POTSDAM",
        tmp_path / "prepared",
        repaired_tiles=("1_1",),
        val_tiles=("2_2",),
        patch_size=4,
        stride=4,
        source_size=(8, 8),
    )
    train_rows = load_manifest(outputs["train"])
    val_rows = load_manifest(outputs["val"])
    assert {row["source_tile"] for row in train_rows} == {"1_1"}
    assert {row["source_tile"] for row in val_rows} == {"2_2"}
    assert all(row["mask_source"] == "processed_original" for row in train_rows + val_rows)


def test_pre_repaired_p0_manifest_rejects_wrong_repair_identity(tmp_path: Path) -> None:
    image_dir = tmp_path / "POTSDAM" / "train" / "images_1024"
    mask_dir = tmp_path / "POTSDAM" / "train" / "masks_1024"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    for patch_index in range(4):
        stem = f"top_potsdam_1_1_RGB_{patch_index}"
        Image.new("RGB", (4, 4)).save(image_dir / f"{stem}.tif")
        Image.new("RGB", (4, 4), ISPRS_PALETTE[0]).save(mask_dir / f"{stem}.png")
    with pytest.raises(ValueError, match="identity mismatch"):
        build_pre_repaired_potsdam_manifests(
            tmp_path / "POTSDAM", tmp_path / "prepared",
            repaired_tiles=("1_1",), val_tiles=("1_1",),
            patch_size=4, stride=4, source_size=(8, 8),
            repair_contract={
                "1_1": {
                    "patch_count": 4,
                    "canonical_patch_manifest_sha256": "0" * 64,
                    "official_source_label_sha256": "1" * 64,
                }
            },
        )


def test_qwen_feature_cache_binds_record_identity(tmp_path: Path) -> None:
    class FakeEncoder:
        def encode(self, image_path: str) -> dict[str, object]:
            return {
                "features": torch.arange(12, dtype=torch.float32).reshape(4, 3),
                "grid_size": (2, 2),
            }

    row = {"id": "sample:1", "image": "image.png", "image_sha256": "abc"}
    Image.new("RGB", (2, 2)).save(tmp_path / "image.png")
    identity = export_qwen_feature_cache(
        FakeEncoder(), [row], tmp_path, tmp_path / "cache", model_identity="qwen-test",
    )
    restored = load_cached_qwen_feature(tmp_path / "cache", row)
    assert identity["feature_dim"] == 3
    assert restored["features"].dtype == torch.float16
    with pytest.raises(ValueError, match="image identity"):
        load_cached_qwen_feature(
            tmp_path / "cache", {**row, "image_sha256": "different"}
        )


def test_route_a_evaluators_accept_offline_feature_cache(tmp_path: Path) -> None:
    class FakeEncoder:
        def encode(self, image_path: str) -> dict[str, object]:
            return {"features": torch.ones((4, 3)), "grid_size": (2, 2)}

    scene_image = tmp_path / "scene.png"
    Image.new("RGB", (2, 2)).save(scene_image)
    scene_row = {
        "id": "scene:1", "image": scene_image.name,
        "image_sha256": "scene-hash", "class_index": 0,
    }
    scene_manifest = tmp_path / "scene.jsonl"
    scene_manifest.write_text(json.dumps(scene_row) + "\n", encoding="utf-8")
    scene_cache = tmp_path / "scene-cache"
    export_qwen_feature_cache(
        FakeEncoder(), [scene_row], tmp_path, scene_cache, model_identity="qwen-test",
    )
    scene_head = tmp_path / "scene-head.pth"
    save_qwen_head_checkpoint(
        scene_head, QwenSceneTokenHead(3, 2),
        class_names=("airport", "forest"), label_map_id="test-scene",
    )
    assert evaluate_scene([
        "--backend", "qwen_tokens", "--data-root", str(tmp_path),
        "--manifest", str(scene_manifest), "--checkpoint", str(scene_head),
        "--qwen-feature-cache", str(scene_cache), "--device", "cpu",
        "--precision", "fp32",
    ]) == 0

    image_dir = tmp_path / "train" / "images_1024"
    mask_dir = tmp_path / "train" / "masks_1024"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    Image.new("RGB", (2, 2)).save(image_dir / "patch.tif")
    Image.new("RGB", (2, 2), ISPRS_PALETTE[0]).save(mask_dir / "patch.png")
    seg_row = {
        "id": "seg:1", "image": "train/images_1024/patch.tif",
        "mask": "train/masks_1024/patch.png", "mask_source": "processed_original",
        "image_sha256": "seg-hash", "source_tile": "1_1", "patch_index": 0,
        "source_width": 2, "source_height": 2, "patch_size": 2,
        "window": {"x0": 0, "y0": 0, "x1": 2, "y1": 2},
    }
    seg_manifest = tmp_path / "seg.jsonl"
    seg_manifest.write_text(json.dumps(seg_row) + "\n", encoding="utf-8")
    seg_cache = tmp_path / "seg-cache"
    export_qwen_feature_cache(
        FakeEncoder(), [seg_row], tmp_path, seg_cache, model_identity="qwen-test",
    )
    seg_head = tmp_path / "seg-head.pth"
    save_qwen_head_checkpoint(
        seg_head, QwenSegmentationTokenHead(3, 6),
        class_names=tuple(f"class-{index}" for index in range(6)),
        label_map_id="test-seg",
    )
    assert evaluate_segmentation([
        "--backend", "qwen_tokens", "--processed-root", str(tmp_path),
        "--prepared-root", str(tmp_path / "prepared"),
        "--manifest", str(seg_manifest), "--checkpoint", str(seg_head),
        "--qwen-feature-cache", str(seg_cache), "--device", "cpu",
        "--precision", "fp32", "--patch-only",
    ]) == 0
