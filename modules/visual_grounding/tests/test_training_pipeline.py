"""Data conversion, loss, metric, and tiny training-loop tests."""

from pathlib import Path
import json

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from modules.visual_grounding.src.data import (
    build_text_vocabulary,
    GroundingFeatureDataset,
    cache_visual_features,
    convert_vrsbench_split,
    grounding_collate_fn,
    load_manifest,
    split_records_by_image,
)
from modules.visual_grounding.src.metrics import (
    GroundingMetricAccumulator,
    StratifiedGroundingMetricAccumulator,
    aligned_box_iou,
)
from modules.visual_grounding.src.model import (
    GroundingHead,
    bbox_from_raw,
    load_grounding_checkpoint,
    encode_text_tokens,
)
from modules.visual_grounding.src.training import (
    GroundingLoss,
    evaluate_grounding_head,
    train_grounding_head,
)
from modules.visual_grounding.scripts.train import build_parser


class FakeEncoder:
    def encode(self, image_path: str) -> dict:
        value = float(len(Path(image_path).stem) % 7 + 1)
        return {
            "features": torch.full((4, 8), value),
            "grid_size": (2, 2),
            "source_feature_dim": 8,
        }


def _build_tiny_vrsbench(root: Path) -> Path:
    for split in ("train", "val"):
        image_dir = root / f"Images_{split}"
        annotation_dir = root / f"Annotations_{split}"
        image_dir.mkdir(parents=True)
        annotation_dir.mkdir(parents=True)
        image_name = f"{split}_scene.png"
        Image.new("RGB", (32, 32), color="white").save(
            image_dir / image_name
        )
        annotation = {
            "image": image_name,
            "objects": [
                {
                    "obj_id": 1,
                    "referring_sentence": "the object on the left",
                    "obj_cls": "ship",
                    "obj_corner": [
                        -0.1, 0.2,
                        0.4, 0.2,
                        0.4, 0.7,
                        -0.1, 0.7,
                    ],
                    "is_unique": True,
                    "flag": False,
                },
                {
                    "obj_id": 2,
                    "referring_sentence": "invalid generated object",
                    "obj_coord": [0.5, 0.5, 0.7, 0.7],
                    "is_unique": False,
                    "flag": True,
                },
            ],
        }
        (annotation_dir / f"{split}_scene.json").write_text(
            json.dumps(annotation),
            encoding="utf-8",
        )
    return root


def test_conversion_cache_dataset_and_collate(tmp_path: Path) -> None:
    dataset_root = _build_tiny_vrsbench(tmp_path / "VRSBench")
    manifest = tmp_path / "train.jsonl"
    stats = convert_vrsbench_split(
        dataset_root,
        "train",
        manifest,
    )

    assert stats["images"] == 1
    assert stats["samples"] == 1
    assert stats["skipped_flag"] == 1
    records = load_manifest(manifest)
    assert records[0]["bbox"] == [0.0, 0.2, 0.4, 0.7]

    cache_dir = tmp_path / "cache"
    cache_stats = cache_visual_features(
        records,
        dataset_root=dataset_root,
        cache_root=cache_dir,
        encoder=FakeEncoder(),
    )
    assert cache_stats["encoded"] == 1

    dataset = GroundingFeatureDataset(
        manifest,
        cache_root=cache_dir,
        text_vocabulary_size=128,
        max_text_tokens=8,
    )
    batch = grounding_collate_fn([dataset[0], dataset[0]])
    assert batch["visual_features"].shape == (2, 4, 8)
    assert batch["visual_mask"].all()
    assert batch["grid_sizes"] == [(2, 2), (2, 2)]
    assert batch["bbox"].shape == (2, 4)
    assert batch["metadata"][0]["object_class"] == "ship"
    assert batch["metadata"][0]["referring_expression"] == "the object on the left"
    assert batch["metadata"][0]["object_index"] == 0
    assert batch["metadata"][0]["obj_id"] == 1


def test_train_dev_split_is_deterministic_and_image_disjoint() -> None:
    records = [
        {
            "sample_id": f"sample-{image_index}-{reference_index}",
            "image": f"Images_train/{image_index}.png",
        }
        for image_index in range(20)
        for reference_index in range(2)
    ]
    train_a, dev_a = split_records_by_image(records, dev_ratio=0.2, seed=42)
    train_b, dev_b = split_records_by_image(records, dev_ratio=0.2, seed=42)

    assert [item["sample_id"] for item in train_a] == [
        item["sample_id"] for item in train_b
    ]
    assert [item["sample_id"] for item in dev_a] == [
        item["sample_id"] for item in dev_b
    ]
    assert {item["image"] for item in train_a}.isdisjoint(
        {item["image"] for item in dev_a}
    )
    assert len(dev_a) == 8


def test_training_vocabulary_is_stable_and_handles_unknown_tokens() -> None:
    records = [
        {"referring_expression": "vehicle on the left"},
        {"referring_expression": "vehicle below the bridge"},
    ]
    vocabulary = build_text_vocabulary(records, max_size=16, min_frequency=1)
    encoded = encode_text_tokens(
        "vehicle beyond",
        vocabulary_size=16,
        max_tokens=4,
        vocabulary=vocabulary,
    )

    assert vocabulary["<unk>"] == 1
    assert 1 < vocabulary["vehicle"] < 16
    assert encoded.tolist()[0][:2] == [vocabulary["vehicle"], 1]


def test_training_parser_separates_model_and_data_seeds() -> None:
    args = build_parser().parse_args([
        "--seed", "3407",
        "--split-seed", "42",
        "--augmentation-seed", "42",
    ])

    assert args.seed == 3407
    assert args.split_seed == 42
    assert args.augmentation_seed == 42


def test_spatial_head_loss_and_metrics_are_finite() -> None:
    model = GroundingHead(
        visual_feature_dim=8,
        hidden_dim=16,
        text_vocabulary_size=128,
        max_text_tokens=8,
    )
    outputs = model(
        torch.ones(2, 4, 8),
        torch.tensor([
            [1, 2, 0, 0, 0, 0, 0, 0],
            [3, 4, 0, 0, 0, 0, 0, 0],
        ]),
        visual_mask=torch.ones(2, 4, dtype=torch.bool),
        grid_sizes=[(2, 2), (2, 2)],
    )
    target_bbox = torch.tensor([
        [0.1, 0.1, 0.5, 0.5],
        [0.4, 0.4, 0.9, 0.9],
    ])
    target_unique = torch.tensor([1.0, 0.0])
    losses = GroundingLoss()(outputs, target_bbox, target_unique)

    assert all(torch.isfinite(value) for value in losses.values())
    predicted = bbox_from_raw(outputs["bbox_raw"])
    ious = aligned_box_iou(predicted, target_bbox)
    assert torch.all((0.0 <= ious) & (ious <= 1.0))

    accumulator = GroundingMetricAccumulator()
    accumulator.update(
        target_bbox,
        target_bbox,
        target_unique,
        target_unique,
    )
    metrics = accumulator.compute()
    assert metrics["acc_at_0.5"] == 1.0
    assert metrics["acc_at_0.7"] == 1.0
    assert metrics["mean_iou"] == pytest.approx(1.0)


def test_v2_head_uses_context_and_exposes_spatial_predictions() -> None:
    torch.manual_seed(7)
    model = GroundingHead(
        visual_feature_dim=8,
        hidden_dim=32,
        text_vocabulary_size=128,
        max_text_tokens=8,
        architecture_version="v2",
        text_encoder_layers=2,
        cross_attention_layers=2,
        attention_heads=4,
        refinement_stages=2,
    ).eval()
    features = torch.arange(64, dtype=torch.float32).reshape(2, 4, 8)
    forward = torch.tensor([
        [1, 2, 3, 0, 0, 0, 0, 0],
        [1, 2, 3, 0, 0, 0, 0, 0],
    ])
    reversed_order = forward.flip(dims=[1])

    first = model(
        features,
        forward,
        visual_mask=torch.ones(2, 4, dtype=torch.bool),
        grid_sizes=[(2, 2), (2, 2)],
    )
    second = model(
        features,
        reversed_order,
        visual_mask=torch.ones(2, 4, dtype=torch.bool),
        grid_sizes=[(2, 2), (2, 2)],
    )

    assert first["attention_logits"].shape == (2, 4)
    assert first["bbox_stages_raw"].shape == (2, 2, 4)
    assert not torch.allclose(first["bbox_raw"], second["bbox_raw"])
    assert model.model_config["architecture_version"] == "v2"
    assert sum(p.numel() for p in model.parameters()) < 20_000_000


def test_round2_default_head_stays_within_weight_budget() -> None:
    model = GroundingHead(
        visual_feature_dim=1024,
        hidden_dim=320,
        text_vocabulary_size=4096,
        max_text_tokens=32,
        architecture_version="v2",
        text_encoder_layers=2,
        cross_attention_layers=2,
        attention_heads=8,
        refinement_stages=2,
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    assert parameter_count < 20_000_000
    assert parameter_count * 4 <= 40 * 1024 * 1024


def test_v2_loss_includes_small_object_and_region_supervision() -> None:
    outputs = {
        "bbox_raw": torch.zeros(2, 4, requires_grad=True),
        "bbox_stages_raw": torch.zeros(2, 2, 4, requires_grad=True),
        "iou_logit": torch.zeros(2, requires_grad=True),
        "uniqueness_logit": torch.zeros(2, requires_grad=True),
        "attention_logits": torch.tensor(
            [[5.0, -5.0, -5.0, -5.0], [-5.0, -5.0, -5.0, 5.0]],
            requires_grad=True,
        ),
    }
    target_bbox = torch.tensor([
        [0.0, 0.0, 0.1, 0.1],
        [0.5, 0.5, 1.0, 1.0],
    ])
    criterion = GroundingLoss(
        center_weight=1.0,
        region_weight=1.0,
        ranking_weight=1.0,
        small_object_weight=2.0,
        small_object_area_threshold=0.05,
        auxiliary_bbox_weight=0.5,
    )
    losses = criterion(
        outputs,
        target_bbox,
        torch.tensor([1.0, 0.0]),
        visual_mask=torch.ones(2, 4, dtype=torch.bool),
        grid_sizes=[(2, 2), (2, 2)],
    )

    assert {
        "center_distance",
        "region",
        "hard_negative_ranking",
        "auxiliary_bbox",
    }.issubset(losses)
    assert all(torch.isfinite(value) for value in losses.values())
    losses["total"].backward()


def test_stratified_metrics_and_failure_diagnostics() -> None:
    metric = StratifiedGroundingMetricAccumulator(failure_limit=2)
    predicted = torch.tensor([
        [0.0, 0.0, 0.09, 0.09],
        [0.0, 0.0, 0.2, 0.2],
    ])
    target = torch.tensor([
        [0.0, 0.0, 0.09, 0.09],
        [0.7, 0.7, 0.9, 0.9],
    ])
    metric.update(
        predicted,
        target,
        torch.tensor([1.0, 0.0]),
        torch.tensor([1.0, 0.0]),
        metadata=[
            {
                "sample_id": "small-ok",
                "object_class": "vehicle",
                "referring_expression": "vehicle on the left",
            },
            {
                "sample_id": "large-fail",
                "object_class": "airport",
                "referring_expression": "the unique airport",
            },
        ],
    )
    results = metric.compute()

    assert results["stratified"]["target_size"]["tiny"]["samples"] == 1
    assert results["stratified"]["uniqueness"]["non_unique"]["samples"] == 1
    assert results["stratified"]["relation"]["absolute_spatial"]["samples"] == 1
    assert results["failures"][0]["sample_id"] == "large-fail"


def test_tiny_training_and_checkpoint_round_trip(tmp_path: Path) -> None:
    dataset_root = _build_tiny_vrsbench(tmp_path / "VRSBench")
    cache_dir = tmp_path / "cache"
    datasets = {}
    for split in ("train", "val"):
        manifest = tmp_path / f"{split}.jsonl"
        convert_vrsbench_split(dataset_root, split, manifest)
        records = load_manifest(manifest)
        cache_visual_features(
            records,
            dataset_root=dataset_root,
            cache_root=cache_dir,
            encoder=FakeEncoder(),
        )
        datasets[split] = GroundingFeatureDataset(
            manifest,
            cache_root=cache_dir,
            text_vocabulary_size=128,
            max_text_tokens=8,
        )

    loaders = {
        split: DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=grounding_collate_fn,
        )
        for split, dataset in datasets.items()
    }
    model = GroundingHead(
        visual_feature_dim=8,
        hidden_dim=16,
        text_vocabulary_size=128,
        max_text_tokens=8,
    )
    model.text_vocabulary = {"<unk>": 1, "the": 2, "object": 3}
    result = train_grounding_head(
        model,
        loaders["train"],
        loaders["val"],
        device="cpu",
        precision="fp32",
        epochs=1,
        learning_rate=1e-3,
        weight_decay=0.0,
        output_dir=tmp_path / "output",
        warmup_ratio=0.1,
        early_stopping_patience=2,
        checkpoint_top_k=2,
    )

    assert Path(result["best_checkpoint"]).is_file()
    assert Path(result["last_checkpoint"]).is_file()
    assert Path(result["best_checkpoints"]["composite"]).is_file()
    assert Path(result["best_checkpoints"]["mean_iou"]).is_file()
    assert Path(result["best_checkpoints"]["acc_at_0.5"]).is_file()
    assert Path(result["best_checkpoints"]["acc_at_0.7"]).is_file()
    assert result["selection_metric"] == "composite"
    last_payload = torch.load(
        result["last_checkpoint"],
        map_location="cpu",
        weights_only=True,
    )
    assert last_payload["best_scores"] == result["best_scores"]
    restored, metadata = load_grounding_checkpoint(
        result["best_checkpoint"],
        default_config={
            "visual_feature_dim": 8,
            "hidden_dim": 16,
            "text_vocabulary_size": 128,
            "max_text_tokens": 8,
        },
    )
    assert isinstance(restored, GroundingHead)
    assert metadata["epoch"] == 0
    assert metadata["text_vocabulary"] == model.text_vocabulary
    metrics = evaluate_grounding_head(
        model,
        loaders["val"],
        device="cpu",
        precision="fp32",
        failure_limit=5,
    )
    assert metrics["samples"] == 1
    assert 0.0 <= metrics["mean_iou"] <= 1.0
    assert "stratified" in metrics
    assert "target_size" in metrics["stratified"]


def test_convert_discovers_nested_annotations(tmp_path: Path) -> None:
    dataset_root = _build_tiny_vrsbench(tmp_path / "VRSBench")
    source = dataset_root / "Annotations_train" / "train_scene.json"
    nested = dataset_root / "Annotations_train" / "nested"
    nested.mkdir()
    source.replace(nested / source.name)

    manifest = tmp_path / "nested.jsonl"
    stats = convert_vrsbench_split(dataset_root, "train", manifest)

    assert stats["annotation_files"] == 1
    assert stats["images"] == 1
    assert len(load_manifest(manifest)) == 1


def test_convert_uses_object_index_when_obj_id_has_multiple_expressions(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "VRSBench"
    image_dir = dataset_root / "Images_train"
    annotation_dir = dataset_root / "Annotations_train"
    image_dir.mkdir(parents=True)
    annotation_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), color="white").save(
        image_dir / "07290_0000.png"
    )
    shared_box = [0.1, 0.2, 0.4, 0.5]
    annotation = {
        "image": "07290_0000.png",
        "objects": [
            {
                "obj_id": 0,
                "obj_cls": "basketball-court",
                "obj_coord": shared_box,
                "referring_sentence": "the basketball court on the left",
                "flag": False,
            },
            {
                "obj_id": 1,
                "obj_cls": "tennis-court",
                "obj_coord": [0.5, 0.1, 0.8, 0.4],
                "referring_sentence": "the upper tennis court",
                "flag": False,
            },
            {
                "obj_id": 2,
                "obj_cls": "tennis-court",
                "obj_coord": [0.5, 0.5, 0.8, 0.8],
                "referring_sentence": "the lower tennis court",
                "flag": False,
            },
            {
                "obj_id": 0,
                "obj_cls": "basketball-court",
                "obj_coord": shared_box,
                "referring_sentence": "the court west of both tennis courts",
                "flag": False,
            },
        ],
    }
    (annotation_dir / "07290_0000.json").write_text(
        json.dumps(annotation),
        encoding="utf-8",
    )
    manifest = tmp_path / "train.jsonl"

    convert_vrsbench_split(dataset_root, "train", manifest)
    records = load_manifest(manifest)

    duplicate_target_records = [
        record for record in records if record["obj_id"] == 0
    ]
    assert len(duplicate_target_records) == 2
    assert [record["object_index"] for record in duplicate_target_records] == [0, 3]
    assert [record["sample_id"] for record in duplicate_target_records] == [
        "train:07290_0000:object-0:obj-0",
        "train:07290_0000:object-3:obj-0",
    ]
    assert len({record["sample_id"] for record in records}) == 4
    assert duplicate_target_records[0]["bbox"] == duplicate_target_records[1]["bbox"]
    assert (
        duplicate_target_records[0]["referring_expression"]
        != duplicate_target_records[1]["referring_expression"]
    )


@pytest.mark.parametrize("sample_id", ["", "duplicate"])
def test_load_manifest_rejects_empty_or_duplicate_sample_ids(
    tmp_path: Path,
    sample_id: str,
) -> None:
    record = {
        "sample_id": sample_id,
        "image": "Images_train/example.png",
        "referring_expression": "the ship",
        "bbox": [0.1, 0.1, 0.2, 0.2],
        "is_unique_target": True,
    }
    records = [record]
    if sample_id == "duplicate":
        records.append(dict(record))
    manifest = tmp_path / "invalid.jsonl"
    manifest.write_text(
        "".join(json.dumps(item) + "\n" for item in records),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sample_id"):
        load_manifest(manifest)


def test_resume_rejects_mismatched_controlled_run_identity(
    tmp_path: Path,
) -> None:
    sample = {
        "sample_ids": ["constant"],
        "visual_features": torch.ones(1, 4, 8),
        "visual_mask": torch.ones(1, 4, dtype=torch.bool),
        "grid_sizes": [(2, 2)],
        "text_token_ids": torch.tensor([[1, 2, 0, 0]]),
        "bbox": torch.tensor([[0.1, 0.1, 0.4, 0.4]]),
        "is_unique_target": torch.tensor([1.0]),
        "metadata": [{
            "sample_id": "constant",
            "object_class": "ship",
            "referring_expression": "ship on the left",
        }],
    }
    output = tmp_path / "resume"
    first = train_grounding_head(
        GroundingHead(
            visual_feature_dim=8,
            hidden_dim=16,
            text_vocabulary_size=32,
            max_text_tokens=4,
        ),
        [sample],
        [sample],
        device="cpu",
        precision="fp32",
        epochs=1,
        learning_rate=0.0,
        weight_decay=0.0,
        output_dir=output,
        checkpoint_top_k=1,
        run_identity={"phase": "screen", "seed": 42, "lr": "1e-4"},
    )

    with pytest.raises(ValueError, match="run identity"):
        train_grounding_head(
            GroundingHead(
                visual_feature_dim=8,
                hidden_dim=16,
                text_vocabulary_size=32,
                max_text_tokens=4,
            ),
            [sample],
            [sample],
            device="cpu",
            precision="fp32",
            epochs=2,
            learning_rate=0.0,
            weight_decay=0.0,
            output_dir=output,
            checkpoint_top_k=1,
            resume_path=first["last_checkpoint"],
            run_identity={"phase": "screen", "seed": 73, "lr": "1e-4"},
        )


def test_early_stopping_stops_constant_training(tmp_path: Path) -> None:
    sample = {
        "sample_ids": ["constant"],
        "visual_features": torch.ones(1, 4, 8),
        "visual_mask": torch.ones(1, 4, dtype=torch.bool),
        "grid_sizes": [(2, 2)],
        "text_token_ids": torch.tensor([[1, 2, 0, 0]]),
        "bbox": torch.tensor([[0.1, 0.1, 0.4, 0.4]]),
        "is_unique_target": torch.tensor([1.0]),
        "metadata": [{
            "sample_id": "constant",
            "object_class": "ship",
            "referring_expression": "ship on the left",
        }],
    }
    result = train_grounding_head(
        GroundingHead(
            visual_feature_dim=8,
            hidden_dim=16,
            text_vocabulary_size=32,
            max_text_tokens=4,
        ),
        [sample],
        [sample],
        device="cpu",
        precision="fp32",
        epochs=5,
        learning_rate=0.0,
        weight_decay=0.0,
        output_dir=tmp_path / "early-stop",
        early_stopping_patience=1,
        checkpoint_top_k=1,
    )

    assert result["stopped_early"] is True
    assert result["epochs_completed"] == 2
