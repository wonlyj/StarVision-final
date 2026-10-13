"""Training pipeline smoke tests for object counting."""

from __future__ import annotations

from pathlib import Path
import json

import pytest
import torch
from PIL import Image

from modules.object_counting.src import training as training_module
from modules.object_counting.src.module import ObjectCountingModule
from modules.object_counting.src.model import (
    MultiScaleObjectDetector,
    TinyObjectDetector,
    build_detector,
    load_detector_checkpoint,
)
from modules.object_counting.src.training import (
    DetectionLoss,
    _set_dataloader_epoch,
    ensure_vrsbench_manifests,
    train_detector,
)


def _make_training_vrsbench(root: Path) -> None:
    for split in ("train", "val"):
        image_dir = root / f"Images_{split}"
        annotation_dir = root / f"Annotations_{split}"
        image_dir.mkdir(parents=True)
        annotation_dir.mkdir(parents=True)
        for index in range(2):
            image_name = f"{split}_{index:04d}.png"
            Image.new("RGB", (48, 48), color=(40 + index * 20, 90, 130)).save(
                image_dir / image_name
            )
            objects = [] if index == 1 else [
                {
                    "obj_cls": "vehicle",
                    "obj_coord": [0.15, 0.2, 0.35, 0.45],
                    "flag": False,
                },
                {
                    "obj_cls": "ship",
                    "obj_coord": [0.55, 0.55, 0.8, 0.8],
                    "flag": False,
                },
            ]
            annotation = {
                "image": image_name,
                "objects": objects,
                "qa_pairs": [],
            }
            (annotation_dir / f"{split}_{index:04d}.json").write_text(
                json.dumps(annotation),
                encoding="utf-8",
            )


def test_train_detector_saves_loadable_checkpoint(tmp_path: Path) -> None:
    dataset_root = tmp_path / "VRSBench"
    output_dir = tmp_path / "outputs"
    _make_training_vrsbench(dataset_root)
    config = {
        "device": "cpu",
        "precision": "fp32",
        "input_size": [32, 32],
        "model_width": 4,
        "class_names": ["vehicle", "ship", "building"],
        "min_confidence": 0.0,
        "nms_iou_threshold": 0.5,
        "max_detections": 4,
        "training": {
            "seed": 7,
            "split_seed": 0,
            "dev_fraction": 0.5,
            "validation_negative_classes_per_image": 1,
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
            "loss": {
                "box_weight": 1.0,
                "objectness_weight": 1.0,
                "class_weight": 1.0,
                "no_object_weight": 0.2,
                "hard_label_weight": 1.0,
                "distill_weight": 0.5,
                "count_loss_weight": 0.1,
            },
        },
    }

    result = train_detector(
        config=config,
        data_root=dataset_root,
        output_dir=output_dir,
        epochs=1,
        batch_size=2,
        num_workers=0,
        learning_rate=1e-3,
        precision="fp32",
        device="cpu",
        max_train_samples=2,
        max_val_samples=2,
        rebuild_manifests=True,
        run_identity={"recipe": "supervised", "seed": 7},
    )

    checkpoint = Path(result["best_checkpoint"])
    assert checkpoint.is_file()
    assert Path(result["last_checkpoint"]).is_file()
    assert result["best_metrics"]["samples"] > 0
    assert result["validation_source"] == "train_dev"
    assert result["data_summary"]["train_images"] == 1
    assert result["data_summary"]["dev_images"] == 1
    assert result["best_metrics"]["negative_queries"]["samples"] == 1
    last_payload = torch.load(
        result["last_checkpoint"], map_location="cpu", weights_only=True
    )
    assert last_payload["run_identity"]["recipe"] == "supervised"
    assert "scaler_state_dict" in last_payload
    assert "epochs_without_improvement" in last_payload
    assert "python_random_state" in last_payload
    assert "torch_random_state" in last_payload

    with pytest.raises(ValueError, match="run identity"):
        train_detector(
            config=config,
            data_root=dataset_root,
            output_dir=output_dir,
            epochs=2,
            batch_size=2,
            num_workers=0,
            learning_rate=1e-3,
            precision="fp32",
            device="cpu",
            max_train_samples=2,
            max_val_samples=2,
            resume=result["last_checkpoint"],
            run_identity={"recipe": "distill", "seed": 7},
        )

    module = ObjectCountingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": False,
        "checkpoint": str(checkpoint),
        "input_size": [32, 32],
        "model_width": 4,
        "min_confidence": 0.0,
        "max_detections": 4,
    })
    inference = module({
        "image": str(dataset_root / "Images_val" / "val_0000.png"),
        "object_type": "vehicle",
    })

    assert inference["status"] == "success"
    assert inference["object_type"] == "vehicle"
    assert isinstance(inference["count"], int)


def test_train_detector_reuses_explicit_prepared_manifests(tmp_path: Path) -> None:
    dataset_root = tmp_path / "VRSBench"
    prepared_root = tmp_path / "prepared"
    output_dir = tmp_path / "outputs"
    _make_training_vrsbench(dataset_root)
    prepared = ensure_vrsbench_manifests(
        dataset_root=dataset_root,
        output_dir=prepared_root,
        class_names=["vehicle", "ship", "building"],
        rebuild=True,
    )
    # If training tries to regenerate manifests from raw annotations, it must fail.
    (dataset_root / "Annotations_train" / "train_0000.json").write_text(
        "not-json",
        encoding="utf-8",
    )
    config = {
        "device": "cpu",
        "precision": "fp32",
        "input_size": [32, 32],
        "model_width": 4,
        "class_names": ["vehicle", "ship", "building"],
        "min_confidence": 0.0,
        "nms_iou_threshold": 0.5,
        "max_detections": 4,
        "training": {
            "seed": 7,
            "split_seed": 0,
            "dev_fraction": 0.5,
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
            "loss": {
                "box_weight": 1.0,
                "objectness_weight": 1.0,
                "class_weight": 1.0,
                "no_object_weight": 0.2,
                "hard_label_weight": 1.0,
                "distill_weight": 0.5,
                "count_loss_weight": 0.1,
            },
        },
    }

    result = train_detector(
        config=config,
        data_root=dataset_root,
        output_dir=output_dir,
        epochs=1,
        batch_size=2,
        num_workers=0,
        learning_rate=1e-3,
        precision="fp32",
        device="cpu",
        max_train_samples=2,
        max_val_samples=2,
        train_manifest=prepared["train"],
        val_manifest=prepared["val"],
    )

    assert Path(result["source_train_manifest"]) == prepared["train"]
    assert Path(result["source_val_manifest"]) == prepared["val"]


def test_detection_loss_accepts_half_positive_weights() -> None:
    """Regression test for fp16 positive weights assigned into fp32 BCE weights."""
    criterion = DetectionLoss(num_classes=2)
    raw_output = torch.zeros((1, 7, 2, 2), dtype=torch.float16)
    target = {
        "boxes": torch.tensor([[0.1, 0.1, 0.4, 0.4]], dtype=torch.float16),
        "labels": torch.tensor([0], dtype=torch.long),
        "scores": torch.tensor([0.9], dtype=torch.float16),
        "is_soft": True,
    }

    losses = criterion(raw_output, [target])

    assert torch.isfinite(losses["loss"])


def test_sampler_randomness_is_rebuilt_from_epoch_identity() -> None:
    class Dataset:
        epoch = -1

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

    class Sampler:
        def __init__(self) -> None:
            self.generator = torch.Generator()

    class Loader:
        def __init__(self) -> None:
            self.dataset = Dataset()
            self.sampler = Sampler()

    first = Loader()
    second = Loader()
    _set_dataloader_epoch(first, epoch=7, seed=42)  # type: ignore[arg-type]
    _set_dataloader_epoch(second, epoch=7, seed=42)  # type: ignore[arg-type]

    assert first.dataset.epoch == 7
    assert torch.equal(
        torch.rand(8, generator=first.sampler.generator),
        torch.rand(8, generator=second.sampler.generator),
    )


def test_resume_checkpoint_keeps_cpu_rng_state_on_cuda_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    run_identity = {"recipe": "supervised", "seed": 42}
    payload = {
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": 3,
        "best_metrics": {"accuracy": 0.5},
        "epochs_without_improvement": 1,
        "run_identity": run_identity,
        "torch_random_state": torch.get_rng_state(),
        "cuda_random_state_all": [],
    }

    def fake_torch_load(
        path: str | Path,
        *,
        map_location: object,
    ) -> dict[str, object]:
        assert Path(path) == Path("checkpoint.pth")
        assert map_location == "cpu"
        return payload

    monkeypatch.setattr(training_module, "_torch_load", fake_torch_load)

    result = training_module._load_resume_checkpoint(
        "checkpoint.pth",
        model,
        optimizer,
        scheduler,
        scaler,
        torch.device("cuda:0"),
        expected_run_identity=run_identity,
    )

    assert result == (3, {"accuracy": 0.5}, 1)


def test_multiscale_detector_exposes_stride_8_16_32_outputs() -> None:
    model = build_detector(
        architecture="tiny_multiscale",
        class_names=["vehicle", "ship"],
        width=8,
    )

    outputs = model(torch.zeros((2, 3, 64, 64)))

    assert isinstance(model, MultiScaleObjectDetector)
    assert {name: tuple(value.shape) for name, value in outputs.items()} == {
        "p3": (2, 7, 8, 8),
        "p4": (2, 7, 4, 4),
        "p5": (2, 7, 2, 2),
    }


def test_multiscale_checkpoint_roundtrip_preserves_architecture(tmp_path: Path) -> None:
    checkpoint = tmp_path / "multiscale.pth"
    model = build_detector(
        architecture="tiny_multiscale",
        class_names=["ship"],
        width=8,
    )
    torch.save({
        "state_dict": model.state_dict(),
        "class_names": ["ship"],
        "model_config": {"width": 8, "architecture": "tiny_multiscale"},
    }, checkpoint)

    loaded, metadata = load_detector_checkpoint(str(checkpoint))

    assert isinstance(loaded, MultiScaleObjectDetector)
    assert metadata["model_config"]["architecture"] == "tiny_multiscale"


def test_detection_loss_accepts_multiscale_outputs() -> None:
    model = build_detector(
        architecture="tiny_multiscale",
        class_names=["vehicle", "ship"],
        width=8,
    )
    outputs = model(torch.zeros((1, 3, 64, 64)))
    target = {
        "boxes": torch.tensor([
            [0.1, 0.1, 0.16, 0.16],
            [0.2, 0.2, 0.8, 0.8],
        ]),
        "labels": torch.tensor([0, 1]),
        "scores": torch.ones(2),
        "is_soft": False,
    }

    losses = DetectionLoss(num_classes=2)(outputs, [target])

    assert torch.isfinite(losses["loss"])
    assert losses["positive_cells"] == 2


def test_count_loss_penalizes_extra_predicted_instances() -> None:
    criterion = DetectionLoss(num_classes=1, count_loss_weight=1.0)
    target = {
        "boxes": torch.tensor([[0.1, 0.1, 0.3, 0.9]], dtype=torch.float32),
        "labels": torch.tensor([0], dtype=torch.long),
        "scores": torch.ones(1),
        "is_soft": False,
    }
    calibrated = torch.full((1, 6, 1, 2), -10.0)
    calibrated[:, 4:, :, 0] = 10.0
    overcounting = calibrated.clone()
    overcounting[:, 4:, :, 1] = 10.0

    calibrated_loss = criterion(calibrated, [target])["count_loss"]
    overcounting_loss = criterion(overcounting, [target])["count_loss"]

    assert overcounting_loss > calibrated_loss + 0.05


def test_teacher_loss_has_no_background_gradient_on_uncovered_image() -> None:
    criterion = DetectionLoss(num_classes=1, distill_weight=0.5)
    raw = torch.zeros((2, 6, 2, 2), requires_grad=True)
    targets = [
        {
            "boxes": torch.zeros((0, 4)),
            "labels": torch.zeros((0,), dtype=torch.long),
            "scores": torch.zeros((0,)),
            "teacher_boxes": torch.tensor([[0.1, 0.1, 0.3, 0.3]]),
            "teacher_labels": torch.tensor([0]),
            "teacher_scores": torch.tensor([0.9]),
        },
        {
            "boxes": torch.zeros((0, 4)),
            "labels": torch.zeros((0,), dtype=torch.long),
            "scores": torch.zeros((0,)),
        },
    ]
    result = criterion._add_teacher_loss({"loss": raw.sum() * 0.0}, raw, targets)

    result["loss"].backward()

    assert raw.grad is not None
    assert torch.count_nonzero(raw.grad[0]) > 0
    assert torch.count_nonzero(raw.grad[1]) == 0


def test_object_counting_module_loads_multiscale_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "multiscale_module.pth"
    model = build_detector(
        architecture="tiny_multiscale",
        class_names=["ship"],
        width=8,
    )
    torch.save({
        "state_dict": model.state_dict(),
        "class_names": ["ship"],
        "model_config": {"width": 8, "architecture": "tiny_multiscale"},
    }, checkpoint)
    image = tmp_path / "scene.png"
    Image.new("RGB", (64, 64), color=(30, 80, 120)).save(image)

    module = ObjectCountingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": False,
        "checkpoint": str(checkpoint),
        "input_size": [64, 64],
        "min_confidence": 0.99,
        "max_detections": 4,
    })
    result = module({"image": str(image), "object_type": "ship"})

    assert result["status"] == "success"
    assert result["count"] == 0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA fp16 training smoke requires a CUDA device",
)
def test_cuda_fp16_train_detector_smoke(tmp_path: Path) -> None:
    """Run a minimal CUDA/fp16 training slice when GPU is available."""
    dataset_root = tmp_path / "VRSBench"
    output_dir = tmp_path / "outputs_fp16"
    _make_training_vrsbench(dataset_root)
    config = {
        "device": "cuda:0",
        "precision": "fp16",
        "input_size": [32, 32],
        "model_width": 4,
        "class_names": ["vehicle", "ship"],
        "min_confidence": 0.0,
        "nms_iou_threshold": 0.5,
        "max_detections": 4,
        "training": {
            "seed": 7,
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
            "loss": {
                "box_weight": 1.0,
                "objectness_weight": 1.0,
                "class_weight": 1.0,
                "no_object_weight": 0.2,
                "hard_label_weight": 1.0,
                "distill_weight": 0.5,
                "count_loss_weight": 0.1,
            },
        },
    }

    result = train_detector(
        config=config,
        data_root=dataset_root,
        output_dir=output_dir,
        epochs=1,
        batch_size=1,
        num_workers=0,
        learning_rate=1e-3,
        precision="fp16",
        device="cuda:0",
        max_train_samples=1,
        max_val_samples=1,
        rebuild_manifests=True,
    )

    assert Path(result["best_checkpoint"]).is_file()
    history = (output_dir / "training_history.jsonl").read_text(encoding="utf-8")
    epoch_record = json.loads(history.strip().splitlines()[-1])
    assert epoch_record["train"]["optimizer_steps"] > 0


def test_plain_relative_checkpoint_resolves_from_project_root() -> None:
    checkpoint = Path(".tmp") / "object_counting_relative_checkpoint.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model = TinyObjectDetector(["ship"], width=4)
    torch.save({
        "state_dict": model.state_dict(),
        "class_names": ["ship"],
        "model_config": {"width": 4},
    }, checkpoint)

    try:
        module = ObjectCountingModule({
            "device": "cpu",
            "precision": "fp32",
            "mock_mode": False,
            "checkpoint": str(checkpoint),
            "input_size": [32, 32],
        })

        assert module.checkpoint_metadata["model_config"]["width"] == 4
    finally:
        checkpoint.unlink(missing_ok=True)
