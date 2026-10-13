"""Independent LAE-DINO teacher exporter tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from modules.object_counting.scripts.export_lae_dino_teacher import (
    LAE_DINO_CLASS_SPEC,
    _create_inferencer,
    build_text_prompt,
    export_predictions,
    finalize_teacher_manifest,
)
from modules.object_counting.src.data import load_manifest
from modules.object_counting.src.model import DEFAULT_CLASS_NAMES


class _FakeInferencer:
    def __init__(self, prediction: dict) -> None:
        self.prediction = prediction
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "predictions": [self.prediction],
            "visualization": [],
        }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    data_root = tmp_path / "VRSBench"
    image_path = data_root / "Images_train" / "example.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (100, 50), color=(10, 20, 30)).save(image_path)

    source_manifest = tmp_path / "train.jsonl"
    source_manifest.write_text(
        json.dumps({
            "sample_id": "vrsbench/train/example",
            "image": "Images_train/example.png",
            "boxes": [],
            "labels": [],
            "scores": [],
        })
        + "\n",
        encoding="utf-8",
    )
    config = tmp_path / "lae.py"
    checkpoint = tmp_path / "lae.pth"
    repository = tmp_path / "LAE-DINO"
    repository.mkdir()
    config.write_text("model = {}\n", encoding="utf-8")
    checkpoint.write_bytes(b"lae-dino-checkpoint")
    return data_root, source_manifest, config, checkpoint, repository


def test_class_spec_matches_project_class_order() -> None:
    assert tuple(item["target"] for item in LAE_DINO_CLASS_SPEC) == tuple(
        DEFAULT_CLASS_NAMES
    )
    assert build_text_prompt().endswith(" .")
    assert "tennis court" in build_text_prompt()
    assert "tennis-court" not in build_text_prompt()


def test_export_filters_scores_normalizes_boxes_and_writes_evidence(
    tmp_path: Path,
) -> None:
    data_root, source_manifest, config, checkpoint, repository = _write_inputs(
        tmp_path
    )
    output_dir = tmp_path / "teacher_export"
    inferencer = _FakeInferencer({
        "labels": [0, 1, 2],
        "scores": [0.9, 0.01, 0.8],
        "bboxes": [
            [10.0, 5.0, 50.0, 25.0],
            [20.0, 10.0, 30.0, 20.0],
            [-5.0, -2.0, 120.0, 60.0],
        ],
    })

    result = export_predictions(
        source_manifest=source_manifest,
        data_root=data_root,
        lae_dino_root=repository,
        config=config,
        checkpoint=checkpoint,
        output_dir=output_dir,
        teacher_version="official-test",
        device="cuda:0",
        score_threshold=0.05,
        inferencer=inferencer,
        synchronize=lambda: None,
        peak_memory_mb=lambda: 321.5,
        repository_commit="a" * 40,
    )

    records = load_manifest(result["raw_manifest"])
    resources = json.loads(Path(result["resource_metadata"]).read_text("utf-8"))
    class_map = json.loads(Path(result["class_map"]).read_text("utf-8"))
    assert records[0]["image"] == "Images_train/example.png"
    assert records[0]["labels"] == [0, 2]
    assert records[0]["scores"] == pytest.approx([0.9, 0.8])
    assert records[0]["boxes"][0] == pytest.approx([0.1, 0.1, 0.5, 0.5])
    assert records[0]["boxes"][1] == pytest.approx([0.0, 0.0, 1.0, 1.0])
    assert resources["complete"] is True
    assert resources["images"] == 1
    assert resources["peak_cuda_memory_mb"] == 321.5
    assert resources["checkpoint_sha256"] == _sha256(checkpoint)
    assert resources["source_manifest_sha256"] == _sha256(source_manifest)
    assert resources["raw_manifest_sha256"] == _sha256(Path(result["raw_manifest"]))
    assert class_map["0"] == "vehicle"
    assert class_map["26"] == "helipad"
    assert inferencer.calls[0]["custom_entities"] is True
    assert inferencer.calls[0]["batch_size"] == 1
    assert inferencer.calls[0]["no_save_pred"] is True


def test_export_rejects_prediction_label_outside_prompt(tmp_path: Path) -> None:
    data_root, source_manifest, config, checkpoint, repository = _write_inputs(
        tmp_path
    )
    inferencer = _FakeInferencer({
        "labels": [len(LAE_DINO_CLASS_SPEC)],
        "scores": [0.9],
        "bboxes": [[0.0, 0.0, 10.0, 10.0]],
    })

    with pytest.raises(ValueError, match="outside LAE-DINO prompt vocabulary"):
        export_predictions(
            source_manifest=source_manifest,
            data_root=data_root,
            lae_dino_root=repository,
            config=config,
            checkpoint=checkpoint,
            output_dir=tmp_path / "teacher_export",
            teacher_version="official-test",
            device="cuda:0",
            score_threshold=0.05,
            inferencer=inferencer,
            synchronize=lambda: None,
            peak_memory_mb=lambda: 0.0,
            repository_commit="a" * 40,
        )

    state = json.loads(
        (tmp_path / "teacher_export" / "export_state.json").read_text("utf-8")
    )
    assert state["status"] == "failed"
    assert (tmp_path / "teacher_export" / "lae_dino_raw.partial.jsonl").is_file()


def test_export_records_inferencer_initialization_failure(tmp_path: Path) -> None:
    data_root, source_manifest, config, checkpoint, repository = _write_inputs(
        tmp_path
    )

    with pytest.raises(RuntimeError, match="initialization failed"):
        export_predictions(
            source_manifest=source_manifest,
            data_root=data_root,
            lae_dino_root=repository,
            config=config,
            checkpoint=checkpoint,
            output_dir=tmp_path / "teacher_export",
            teacher_version="official-test",
            device="cuda:0",
            score_threshold=0.05,
            inferencer_factory=lambda **_kwargs: (
                _ for _ in ()
            ).throw(RuntimeError("initialization failed")),
            synchronize=lambda: None,
            peak_memory_mb=lambda: 0.0,
            repository_commit="a" * 40,
        )

    state = json.loads(
        (tmp_path / "teacher_export" / "export_state.json").read_text("utf-8")
    )
    assert state["status"] == "failed"
    assert state["error_type"] == "RuntimeError"


def test_create_inferencer_initializes_from_official_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "LAE-DINO"
    source_root = repository / "mmdetection_lae"
    source_root.mkdir(parents=True)
    config = source_root / "configs" / "lae.py"
    checkpoint = tmp_path / "teacher.pth"
    config.parent.mkdir()
    config.write_text("model = {}\n", encoding="utf-8")
    checkpoint.write_bytes(b"checkpoint")
    observed: dict[str, str] = {}

    class _Config:
        @classmethod
        def fromfile(cls, _path: str) -> SimpleNamespace:
            return SimpleNamespace(
                test_dataloader=SimpleNamespace(
                    dataset=SimpleNamespace(
                        pipeline=[{"type": "LoadImageFromFile"}],
                    )
                )
            )

    class _DetInferencer:
        def __init__(self, **_kwargs) -> None:
            observed["cwd"] = str(Path.cwd())

    mmengine_module = ModuleType("mmengine")
    mmengine_module.Config = _Config
    misc_module = ModuleType("mmdet.utils.misc")
    misc_module.get_test_pipeline_cfg = (
        lambda cfg: cfg.test_dataloader.dataset.pipeline
    )
    monkeypatch.setitem(sys.modules, "mmengine", mmengine_module)
    monkeypatch.setitem(
        sys.modules,
        "mmdet.apis",
        type("_Apis", (), {"DetInferencer": _DetInferencer}),
    )
    monkeypatch.setitem(sys.modules, "mmdet.utils.misc", misc_module)

    _create_inferencer(
        repository=repository,
        config=config,
        checkpoint=checkpoint,
        device="cuda:0",
    )

    assert Path(observed["cwd"]) == source_root


def test_create_inferencer_adapts_concat_dataset_for_annotation_free_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "LAE-DINO"
    source_root = repository / "mmdetection_lae"
    source_root.mkdir(parents=True)
    config = source_root / "configs" / "lae.py"
    checkpoint = tmp_path / "teacher.pth"
    config.parent.mkdir()
    config.write_text("model = {}\n", encoding="utf-8")
    checkpoint.write_bytes(b"checkpoint")
    observed: dict[str, object] = {}

    def _new_config() -> SimpleNamespace:
        child_pipeline = [
            {"type": "LoadImageFromFile"},
            {"type": "LoadAnnotations", "with_bbox": True},
            {"type": "PackDetInputs"},
        ]
        return SimpleNamespace(
            test_dataloader=SimpleNamespace(
                dataset=SimpleNamespace(
                    type="ConcatDataset",
                    datasets=[SimpleNamespace(pipeline=child_pipeline)],
                )
            )
        )

    class _Config:
        @classmethod
        def fromfile(cls, path: str) -> SimpleNamespace:
            observed["config_path"] = path
            return _new_config()

    def _get_test_pipeline_cfg(cfg: SimpleNamespace) -> list[dict]:
        return cfg.test_dataloader.dataset.datasets[0].pipeline

    class _DetInferencer:
        def __init__(self, *, model, **_kwargs) -> None:
            cfg = _Config.fromfile(model) if isinstance(model, str) else model
            observed["model"] = model
            observed["pipeline"] = cfg.test_dataloader.dataset.pipeline

    mmengine_module = ModuleType("mmengine")
    mmengine_module.Config = _Config
    apis_module = ModuleType("mmdet.apis")
    apis_module.DetInferencer = _DetInferencer
    utils_module = ModuleType("mmdet.utils")
    misc_module = ModuleType("mmdet.utils.misc")
    misc_module.get_test_pipeline_cfg = _get_test_pipeline_cfg
    monkeypatch.setitem(sys.modules, "mmengine", mmengine_module)
    monkeypatch.setitem(sys.modules, "mmdet.apis", apis_module)
    monkeypatch.setitem(sys.modules, "mmdet.utils", utils_module)
    monkeypatch.setitem(sys.modules, "mmdet.utils.misc", misc_module)

    _create_inferencer(
        repository=repository,
        config=config,
        checkpoint=checkpoint,
        device="cuda:0",
    )

    assert observed["config_path"] == str(config)
    assert not isinstance(observed["model"], str)
    assert [
        transform["type"] for transform in observed["pipeline"]
    ] == ["LoadImageFromFile", "PackDetInputs"]


def test_resume_rejects_changed_export_identity(tmp_path: Path) -> None:
    data_root, source_manifest, config, checkpoint, repository = _write_inputs(
        tmp_path
    )
    output_dir = tmp_path / "teacher_export"
    bad = _FakeInferencer({
        "labels": [len(LAE_DINO_CLASS_SPEC)],
        "scores": [0.9],
        "bboxes": [[0.0, 0.0, 10.0, 10.0]],
    })
    with pytest.raises(ValueError):
        export_predictions(
            source_manifest=source_manifest,
            data_root=data_root,
            lae_dino_root=repository,
            config=config,
            checkpoint=checkpoint,
            output_dir=output_dir,
            teacher_version="official-test",
            device="cuda:0",
            score_threshold=0.05,
            inferencer=bad,
            synchronize=lambda: None,
            peak_memory_mb=lambda: 0.0,
            repository_commit="a" * 40,
        )

    with pytest.raises(ValueError, match="resume identity"):
        export_predictions(
            source_manifest=source_manifest,
            data_root=data_root,
            lae_dino_root=repository,
            config=config,
            checkpoint=checkpoint,
            output_dir=output_dir,
            teacher_version="official-test",
            device="cuda:0",
            score_threshold=0.1,
            resume=True,
            inferencer=_FakeInferencer({
                "labels": [],
                "scores": [],
                "bboxes": [],
            }),
            synchronize=lambda: None,
            peak_memory_mb=lambda: 0.0,
            repository_commit="a" * 40,
        )


def test_finalize_writes_auditable_manifest_and_matching_metadata(
    tmp_path: Path,
) -> None:
    data_root, source_manifest, config, checkpoint, repository = _write_inputs(
        tmp_path
    )
    export = export_predictions(
        source_manifest=source_manifest,
        data_root=data_root,
        lae_dino_root=repository,
        config=config,
        checkpoint=checkpoint,
        output_dir=tmp_path / "teacher_export",
        teacher_version="official-test",
        device="cuda:0",
        score_threshold=0.05,
        inferencer=_FakeInferencer({
            "labels": [1],
            "scores": [0.9],
            "bboxes": [[10.0, 5.0, 50.0, 25.0]],
        }),
        synchronize=lambda: None,
        peak_memory_mb=lambda: 10.0,
        repository_commit="a" * 40,
    )
    teacher_manifest = tmp_path / "approved" / "lae_dino_teacher.jsonl"

    result = finalize_teacher_manifest(
        raw_manifest=export["raw_manifest"],
        resource_metadata=export["resource_metadata"],
        class_map=export["class_map"],
        checkpoint=checkpoint,
        output_manifest=teacher_manifest,
    )

    record = load_manifest(teacher_manifest)[0]
    metadata = json.loads(Path(result["metadata"]).read_text("utf-8"))
    assert record["labels"] == [1]
    assert record["teacher"]["teacher_name"] == "LAE-DINO"
    assert record["teacher"]["teacher_license"] == "MIT"
    assert record["teacher"]["checkpoint_sha256"] == _sha256(checkpoint)
    assert metadata["teacher_version"] == "official-test"
    assert metadata["checkpoint_sha256"] == _sha256(checkpoint)
    assert metadata["complete"] is True


def test_finalize_rejects_tampered_raw_manifest(tmp_path: Path) -> None:
    data_root, source_manifest, config, checkpoint, repository = _write_inputs(
        tmp_path
    )
    export = export_predictions(
        source_manifest=source_manifest,
        data_root=data_root,
        lae_dino_root=repository,
        config=config,
        checkpoint=checkpoint,
        output_dir=tmp_path / "teacher_export",
        teacher_version="official-test",
        device="cuda:0",
        score_threshold=0.05,
        inferencer=_FakeInferencer({
            "labels": [],
            "scores": [],
            "bboxes": [],
        }),
        synchronize=lambda: None,
        peak_memory_mb=lambda: 0.0,
        repository_commit="a" * 40,
    )
    Path(export["raw_manifest"]).write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="raw manifest SHA256"):
        finalize_teacher_manifest(
            raw_manifest=export["raw_manifest"],
            resource_metadata=export["resource_metadata"],
            class_map=export["class_map"],
            checkpoint=checkpoint,
            output_manifest=tmp_path / "teacher.jsonl",
        )


def test_finalize_rejects_tampered_class_map(tmp_path: Path) -> None:
    data_root, source_manifest, config, checkpoint, repository = _write_inputs(
        tmp_path
    )
    export = export_predictions(
        source_manifest=source_manifest,
        data_root=data_root,
        lae_dino_root=repository,
        config=config,
        checkpoint=checkpoint,
        output_dir=tmp_path / "teacher_export",
        teacher_version="official-test",
        inferencer=_FakeInferencer({
            "labels": [],
            "scores": [],
            "bboxes": [],
        }),
        synchronize=lambda: None,
        peak_memory_mb=lambda: 0.0,
        repository_commit="a" * 40,
    )
    class_map = Path(export["class_map"])
    mapping = json.loads(class_map.read_text("utf-8"))
    mapping["0"] = "ship"
    class_map.write_text(json.dumps(mapping), encoding="utf-8")

    with pytest.raises(ValueError, match="class map SHA256"):
        finalize_teacher_manifest(
            raw_manifest=export["raw_manifest"],
            resource_metadata=export["resource_metadata"],
            class_map=class_map,
            checkpoint=checkpoint,
            output_manifest=tmp_path / "teacher.jsonl",
        )


def test_finalize_rejects_tampered_export_identity(tmp_path: Path) -> None:
    data_root, source_manifest, config, checkpoint, repository = _write_inputs(
        tmp_path
    )
    export = export_predictions(
        source_manifest=source_manifest,
        data_root=data_root,
        lae_dino_root=repository,
        config=config,
        checkpoint=checkpoint,
        output_dir=tmp_path / "teacher_export",
        teacher_version="official-test",
        inferencer=_FakeInferencer({
            "labels": [],
            "scores": [],
            "bboxes": [],
        }),
        synchronize=lambda: None,
        peak_memory_mb=lambda: 0.0,
        repository_commit="a" * 40,
    )
    resources = Path(export["resource_metadata"])
    payload = json.loads(resources.read_text("utf-8"))
    payload["teacher_version"] = "tampered"
    resources.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="export identity SHA256"):
        finalize_teacher_manifest(
            raw_manifest=export["raw_manifest"],
            resource_metadata=resources,
            class_map=export["class_map"],
            checkpoint=checkpoint,
            output_manifest=tmp_path / "teacher.jsonl",
        )
