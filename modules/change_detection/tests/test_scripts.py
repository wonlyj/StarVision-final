import json
import hashlib
from pathlib import Path

import numpy as np

from modules.change_detection.scripts.export_teacher_logits import (
    main as export_teacher_logits_main,
)
from modules.change_detection.scripts.train import main as train_main


FIXTURES = Path(__file__).parent / "fixtures"
MASK_PGM = b"P2\n2 2\n255\n0 255\n0 255\n"


def teacher_row(sample_id: str, logits_path: Path) -> dict[str, str]:
    return {
        "id": sample_id,
        "teacher_logits": str(logits_path),
        "output_kind": "raw_logits",
        "sha256": hashlib.sha256(logits_path.read_bytes()).hexdigest(),
        "teacher_checkpoint_sha256": "checkpoint-hash",
    }


def test_train_dry_run_reports_change_detection_plan(capsys):
    code = train_main(["--dry-run"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "train"
    assert plan["module"] == "change_detection"
    assert plan["model"] == "tinycd"
    assert plan["dataset"] == "LEVIR-MCI"


def test_train_prepare_only_writes_levir_manifest(tmp_path, capsys):
    data_root = tmp_path / "levir_cd"
    (data_root / "A").mkdir(parents=True)
    (data_root / "B").mkdir()
    (data_root / "label").mkdir()
    before = data_root / "A" / "sample.ppm"
    after = data_root / "B" / "sample.ppm"
    mask = data_root / "label" / "sample.pgm"
    before.write_bytes((FIXTURES / "before.ppm").read_bytes())
    after.write_bytes((FIXTURES / "after.ppm").read_bytes())
    mask.write_bytes(MASK_PGM)
    (data_root / "annotations.json").write_text(
        json.dumps([
            {
                "id": "sample",
                "image_t1": "A/sample.ppm",
                "image_t2": "B/sample.ppm",
                "mask": "label/sample.pgm",
            }
        ]),
        encoding="utf-8",
    )
    output = tmp_path / "manifest.jsonl"

    code = train_main([
        "--prepare-only",
        "--data-root",
        str(data_root),
        "--prepared-output",
        str(output),
    ])

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["prepared_samples"] == 1
    record = json.loads(output.read_text(encoding="utf-8").strip())
    assert record["id"] == "sample"
    assert record["images"] == [str(before.resolve()), str(after.resolve())]
    assert record["mask"] == str(mask.resolve())


def test_train_distill_requires_teacher_logits_manifest(tmp_path, capsys):
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(
        json.dumps({
            "id": "sample",
            "image_t1": str(tmp_path / "before.ppm"),
            "image_t2": str(tmp_path / "after.ppm"),
            "mask": str(tmp_path / "mask.pgm"),
        }) + "\n",
        encoding="utf-8",
    )

    code = train_main([
        "--train-jsonl",
        str(manifest),
        "--distill",
    ])

    captured = capsys.readouterr()
    assert code == 2
    assert "--teacher-logits-jsonl is required when --distill is set" in captured.err


def test_train_distills_tinycd_from_cached_teacher_logits(tmp_path, capsys):
    before = tmp_path / "before.ppm"
    after = tmp_path / "after.ppm"
    mask = tmp_path / "mask.pgm"
    before.write_bytes((FIXTURES / "before.ppm").read_bytes())
    after.write_bytes((FIXTURES / "after.ppm").read_bytes())
    mask.write_bytes(MASK_PGM)

    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps({
            "id": "sample",
            "image_t1": str(before),
            "image_t2": str(after),
            "images": [str(before), str(after)],
            "mask": str(mask),
        }) + "\n",
        encoding="utf-8",
    )

    logits_path = tmp_path / "sample_logits.npy"
    np.save(
        logits_path,
        np.array([
            [[4.0, 0.0], [4.0, 0.0]],
            [[0.0, 4.0], [0.0, 4.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ], dtype=np.float32),
    )
    teacher_jsonl = tmp_path / "teacher_logits.jsonl"
    teacher_jsonl.write_text(
        json.dumps(teacher_row("sample", logits_path)) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "change_detector.pth"

    code = train_main([
        "--train-jsonl",
        str(train_jsonl),
        "--distill",
        "--teacher-logits-jsonl",
        str(teacher_jsonl),
        "--alpha",
        "0.3",
        "--temperature",
        "4.0",
        "--output",
        str(output),
        "--epochs",
        "1",
        "--batch-size",
        "1",
        "--max-steps",
        "1",
        "--input-size",
        "2,2",
        "--device",
        "cpu",
        "--precision",
        "fp32",
    ])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["training_method"] == "fp32 supervised + distillation"
    assert result["distillation"] == {
        "enabled": True,
        "teacher_logits_jsonl": str(teacher_jsonl.resolve()),
        "alpha": 0.3,
        "temperature": 4.0,
    }
    assert output.is_file()


def test_train_distills_with_augmentation_and_teacher_logits(tmp_path, capsys, monkeypatch):
    before = tmp_path / "before.ppm"
    after = tmp_path / "after.ppm"
    mask = tmp_path / "mask.pgm"
    before.write_bytes((FIXTURES / "before.ppm").read_bytes())
    after.write_bytes((FIXTURES / "after.ppm").read_bytes())
    mask.write_bytes(MASK_PGM)
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps({
            "id": "sample",
            "image_t1": str(before),
            "image_t2": str(after),
            "images": [str(before), str(after)],
            "mask": str(mask),
        }) + "\n",
        encoding="utf-8",
    )
    logits_path = tmp_path / "sample_logits.npy"
    np.save(
        logits_path,
        np.array([
            [[4.0, 0.0], [4.0, 0.0]],
            [[0.0, 4.0], [0.0, 4.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ], dtype=np.float32),
    )
    teacher_jsonl = tmp_path / "teacher_logits.jsonl"
    teacher_jsonl.write_text(
        json.dumps(teacher_row("sample", logits_path)) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "change_detector_augmented.pth"
    monkeypatch.setattr("modules.change_detection.scripts.train.random.random", lambda: 0.0)
    monkeypatch.setattr("modules.change_detection.scripts.train.random.randint", lambda _a, _b: 1)

    code = train_main([
        "--train-jsonl",
        str(train_jsonl),
        "--distill",
        "--teacher-logits-jsonl",
        str(teacher_jsonl),
        "--output",
        str(output),
        "--epochs",
        "1",
        "--batch-size",
        "1",
        "--max-steps",
        "1",
        "--input-size",
        "2,2",
        "--device",
        "cpu",
        "--precision",
        "fp32",
        "--augment",
        "hflip,vflip,rot90",
    ])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["distillation"]["enabled"] is True
    assert result["augmentation"] == ["hflip", "vflip", "rot90"]
    assert output.is_file()


def test_train_supports_imbalance_loss_metadata(tmp_path, capsys):
    before = tmp_path / "before.ppm"
    after = tmp_path / "after.ppm"
    mask = tmp_path / "mask.pgm"
    before.write_bytes((FIXTURES / "before.ppm").read_bytes())
    after.write_bytes((FIXTURES / "after.ppm").read_bytes())
    mask.write_bytes(MASK_PGM)
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps({
            "id": "sample",
            "image_t1": str(before),
            "image_t2": str(after),
            "images": [str(before), str(after)],
            "mask": str(mask),
        }) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "weighted.pth"

    code = train_main([
        "--train-jsonl",
        str(train_jsonl),
        "--output",
        str(output),
        "--loss-type",
        "ce_dice",
        "--class-weights",
        "1,4",
        "--dice-weight",
        "0.7",
        "--epochs",
        "1",
        "--batch-size",
        "1",
        "--max-steps",
        "1",
        "--input-size",
        "2,2",
        "--device",
        "cpu",
        "--precision",
        "fp32",
        "--augment",
        "hflip,vflip",
    ])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["loss"] == {
        "loss_type": "ce_dice",
        "class_weights": [1.0, 4.0],
        "dice_weight": 0.7,
        "focal_gamma": 2.0,
    }
    assert result["augmentation"] == ["hflip", "vflip"]
    assert output.is_file()


def test_train_saves_best_checkpoint_from_validation_jsonl(tmp_path, capsys):
    before = tmp_path / "before.ppm"
    after = tmp_path / "after.ppm"
    mask = tmp_path / "mask.pgm"
    before.write_bytes((FIXTURES / "before.ppm").read_bytes())
    after.write_bytes((FIXTURES / "after.ppm").read_bytes())
    mask.write_bytes(MASK_PGM)
    row = {
        "id": "sample",
        "image_t1": str(before),
        "image_t2": str(after),
        "images": [str(before), str(after)],
        "mask": str(mask),
    }
    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"
    train_jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")
    val_jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")
    output = tmp_path / "last.pth"
    best_output = tmp_path / "best.pth"

    code = train_main([
        "--train-jsonl",
        str(train_jsonl),
        "--val-jsonl",
        str(val_jsonl),
        "--output",
        str(output),
        "--best-output",
        str(best_output),
        "--epochs",
        "1",
        "--batch-size",
        "1",
        "--max-steps",
        "1",
        "--input-size",
        "2,2",
        "--device",
        "cpu",
        "--precision",
        "fp32",
    ])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["checkpoint"] == str(output.resolve())
    assert result["best_checkpoint"] == str(best_output.resolve())
    assert result["best_metrics"]["epoch"] == 1
    assert 0.0 <= result["best_metrics"]["f1_change"] <= 1.0
    assert 0.0 <= result["best_metrics"]["miou"] <= 1.0
    assert output.is_file()
    assert best_output.is_file()


def test_legacy_mask_to_logits_export_is_rejected(tmp_path, capsys):
    before = tmp_path / "before.ppm"
    after = tmp_path / "after.ppm"
    mask = tmp_path / "mask.pgm"
    before.write_bytes((FIXTURES / "before.ppm").read_bytes())
    after.write_bytes((FIXTURES / "after.ppm").read_bytes())
    mask.write_bytes(MASK_PGM)
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps({
            "id": "sample",
            "image_t1": str(before),
            "image_t2": str(after),
            "images": [str(before), str(after)],
            "mask": str(mask),
        }) + "\n",
        encoding="utf-8",
    )
    fake_teacher = tmp_path / "fake_teacher.py"
    fake_teacher.write_text(
        "\n".join([
            "from pathlib import Path",
            "import argparse",
            "parser = argparse.ArgumentParser()",
            "parser.add_argument('--imgA_path')",
            "parser.add_argument('--imgB_path')",
            "parser.add_argument('--mask_save_path')",
            "args = parser.parse_args()",
            "Path(args.mask_save_path).write_bytes(b'P2\\n2 2\\n255\\n0 255\\n0 255\\n')",
        ]),
        encoding="utf-8",
    )
    output_jsonl = tmp_path / "teacher_logits.jsonl"
    logits_dir = tmp_path / "teacher_logits"
    masks_dir = tmp_path / "teacher_masks"

    code = export_teacher_logits_main([
        "--train-jsonl",
        str(train_jsonl),
        "--teacher-command",
        f"python {fake_teacher} --imgA_path {{image_t1}} --imgB_path {{image_t2}} "
        f"--mask_save_path {{mask_output}}",
        "--output-jsonl",
        str(output_jsonl),
        "--logits-dir",
        str(logits_dir),
        "--mask-dir",
        str(masks_dir),
        "--num-classes",
        "3",
        "--logit-margin",
        "5.0",
    ])

    captured = capsys.readouterr()
    assert code == 2
    assert "pseudo-label export is disabled" in captured.err
    assert not output_jsonl.exists()


