import json
import hashlib
from pathlib import Path

import numpy as np
import pytest

from modules.change_detection.scripts import train
from modules.change_detection.scripts.evaluate import evaluate_mask_files
from modules.change_detection.src.model import TinyCDLite, TorchTinyCDDetector


FIXTURES = Path(__file__).parent / "fixtures"
MASK_PGM = b"P2\n2 2\n255\n0 255\n0 255\n"


def _write_mask(path: Path, values: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(values.astype(np.uint8), mode="L").save(path)


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _teacher_row(sample_id: str, logits_path: Path) -> dict[str, str]:
    return {
        "id": sample_id,
        "teacher_logits": str(logits_path),
        "output_kind": "raw_logits",
        "sha256": hashlib.sha256(logits_path.read_bytes()).hexdigest(),
        "teacher_checkpoint_sha256": "checkpoint-hash",
    }


def test_load_mask_maps_levir_mci_labels_to_binary(tmp_path):
    mask_path = tmp_path / "mask.png"
    _write_mask(mask_path, np.array([[0, 128, 255]], dtype=np.uint8))

    mask = train.load_mask_array(str(mask_path), (1, 3))

    np.testing.assert_array_equal(mask, np.array([[0, 1, 1]], dtype=np.uint8))


def test_load_mask_rejects_unknown_label_values(tmp_path):
    mask_path = tmp_path / "mask.png"
    _write_mask(mask_path, np.array([[0, 64, 255]], dtype=np.uint8))

    with pytest.raises(ValueError, match="unsupported LEVIR-MCI label values.*64"):
        train.load_mask_array(str(mask_path), (1, 3))


def test_teacher_three_class_probabilities_collapse_to_binary_change():
    torch = pytest.importorskip("torch")
    teacher = torch.tensor([[[[2.0]], [[1.0]], [[0.0]]]])
    temperature = 3.0

    binary = train.collapse_teacher_logits(teacher, temperature)

    original_probs = torch.softmax(teacher / temperature, dim=1)
    binary_probs = torch.softmax(binary, dim=1)
    torch.testing.assert_close(binary_probs[:, 0], original_probs[:, 0])
    torch.testing.assert_close(
        binary_probs[:, 1],
        original_probs[:, 1] + original_probs[:, 2],
    )


def test_distillation_kl_is_invariant_to_repeated_spatial_pixels():
    torch = pytest.importorskip("torch")
    student = torch.tensor([[[[0.2]], [[-0.3]]]])
    teacher = torch.tensor([[[[1.5]], [[0.4]], [[-0.2]]]])

    small = train.distillation_kl_loss(student, teacher, temperature=4.0)
    large = train.distillation_kl_loss(
        student.repeat(1, 1, 8, 8),
        teacher.repeat(1, 1, 8, 8),
        temperature=4.0,
    )

    torch.testing.assert_close(small, large)


def test_student_detection_head_is_binary():
    torch = pytest.importorskip("torch")
    model = TinyCDLite()

    logits = model(torch.zeros(1, 3, 2, 2), torch.zeros(1, 3, 2, 2))

    assert logits.shape == (1, 2, 2, 2)


def test_runtime_applies_binary_change_confidence_threshold():
    torch = pytest.importorskip("torch")

    class FixedModel:
        def __call__(self, _image_t1, _image_t2):
            return torch.tensor([[[[0.0]], [[0.4]]]])

    detector = object.__new__(TorchTinyCDDetector)
    detector.device = "cpu"
    detector.model = FixedModel()
    image = np.zeros((1, 1, 3), dtype=np.float32)

    accepted = detector.predict(image, image, confidence_threshold=0.5)
    rejected = detector.predict(image, image, confidence_threshold=0.7)

    assert accepted["mask"].item() == 1
    assert rejected["mask"].item() == 0


def test_evaluate_rejects_duplicate_prediction_ids(tmp_path):
    mask_path = tmp_path / "mask.png"
    _write_mask(mask_path, np.array([[0, 255]], dtype=np.uint8))
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    duplicate = {"id": "sample", "mask": str(mask_path)}
    _write_manifest(predictions, [duplicate, duplicate])
    _write_manifest(references, [duplicate])

    with pytest.raises(ValueError, match="duplicate id.*sample"):
        evaluate_mask_files(predictions, references)


def test_evaluate_rejects_missing_prediction_ids(tmp_path):
    mask_path = tmp_path / "mask.png"
    _write_mask(mask_path, np.array([[0, 255]], dtype=np.uint8))
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    _write_manifest(predictions, [{"id": "one", "mask": str(mask_path)}])
    _write_manifest(
        references,
        [
            {"id": "one", "mask": str(mask_path)},
            {"id": "two", "mask": str(mask_path)},
        ],
    )

    with pytest.raises(ValueError, match="mask id mismatch.*missing=1"):
        evaluate_mask_files(predictions, references)


def test_evaluate_resolves_mask_paths_relative_to_manifest(tmp_path):
    mask_path = tmp_path / "mask.png"
    _write_mask(mask_path, np.array([[0, 255]], dtype=np.uint8))
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    row = {"id": "sample", "mask": "mask.png"}
    _write_manifest(predictions, [row])
    _write_manifest(references, [row])

    result = evaluate_mask_files(predictions, references)

    assert result["coverage"] == 1.0
    assert result["metrics"]["f1_change"] == 1.0


def test_teacher_manifest_rejects_duplicate_ids(tmp_path):
    logits_path = tmp_path / "teacher.npy"
    np.save(logits_path, np.zeros((3, 2, 2), dtype=np.float32))
    manifest = tmp_path / "teacher.jsonl"
    row = _teacher_row("sample", logits_path)
    _write_manifest(manifest, [row, row])

    with pytest.raises(ValueError, match="duplicate teacher logits id.*sample"):
        train.load_teacher_logits_index(str(manifest))


def test_teacher_manifest_requires_exact_training_coverage(tmp_path):
    logits_path = tmp_path / "teacher.npy"
    np.save(logits_path, np.zeros((3, 2, 2), dtype=np.float32))
    manifest = tmp_path / "teacher.jsonl"
    _write_manifest(
        manifest,
        [
            _teacher_row("one", logits_path),
            _teacher_row("extra", logits_path),
        ],
    )
    index = train.load_teacher_logits_index(str(manifest))

    with pytest.raises(ValueError, match="teacher logits id mismatch.*missing=1.*unexpected=1"):
        train.validate_teacher_logits_coverage(
            [{"id": "one"}, {"id": "two"}],
            index,
        )


def test_teacher_logits_reject_nonfinite_values(tmp_path):
    logits_path = tmp_path / "teacher.npy"
    values = np.zeros((3, 2, 2), dtype=np.float32)
    values[1, 0, 0] = np.nan
    np.save(logits_path, values)

    with pytest.raises(ValueError, match="NaN or Inf"):
        train.load_teacher_logits_array(logits_path, "sample")


def test_teacher_manifest_rejects_logits_hash_mismatch(tmp_path):
    logits_path = tmp_path / "teacher.npy"
    np.save(logits_path, np.zeros((3, 2, 2), dtype=np.float32))
    manifest = tmp_path / "teacher.jsonl"
    row = _teacher_row("sample", logits_path)
    row["sha256"] = "0" * 64
    _write_manifest(manifest, [row])

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        train.load_teacher_logits_index(str(manifest))


def test_training_manifest_resolves_paths_relative_to_manifest(tmp_path):
    before = tmp_path / "before.ppm"
    after = tmp_path / "after.ppm"
    mask = tmp_path / "mask.pgm"
    before.write_bytes((FIXTURES / "before.ppm").read_bytes())
    after.write_bytes((FIXTURES / "after.ppm").read_bytes())
    mask.write_bytes(MASK_PGM)
    manifest = tmp_path / "train.jsonl"
    _write_manifest(
        manifest,
        [{"id": "sample", "image_t1": "before.ppm", "image_t2": "after.ppm", "mask": "mask.pgm"}],
    )

    rows = train.load_jsonl(manifest)

    assert rows[0]["image_t1"] == str(before.resolve())
    assert rows[0]["image_t2"] == str(after.resolve())
    assert rows[0]["mask"] == str(mask.resolve())


def test_training_manifest_rejects_duplicate_ids(tmp_path):
    manifest = tmp_path / "train.jsonl"
    row = {"id": "sample"}
    _write_manifest(manifest, [row, row])

    with pytest.raises(ValueError, match="duplicate training id.*sample"):
        train.load_jsonl(manifest)


def _training_args(
    manifest: Path,
    output: Path,
    max_steps: int,
    resume: Path | None = None,
) -> list[str]:
    args = [
        "--train-jsonl",
        str(manifest),
        "--output",
        str(output),
        "--epochs",
        "2",
        "--batch-size",
        "1",
        "--max-steps",
        str(max_steps),
        "--input-size",
        "2,2",
        "--device",
        "cpu",
        "--precision",
        "fp32",
        "--seed",
        "123",
    ]
    if resume is not None:
        args.extend(["--resume-from-checkpoint", str(resume)])
    return args


def test_resume_restores_full_training_state(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    before = tmp_path / "before.ppm"
    after = tmp_path / "after.ppm"
    mask = tmp_path / "mask.pgm"
    before.write_bytes((FIXTURES / "before.ppm").read_bytes())
    after.write_bytes((FIXTURES / "after.ppm").read_bytes())
    mask.write_bytes(MASK_PGM)
    manifest = tmp_path / "train.jsonl"
    _write_manifest(
        manifest,
        [{
            "id": "sample",
            "image_t1": str(before),
            "image_t2": str(after),
            "mask": str(mask),
        }],
    )
    uninterrupted = tmp_path / "uninterrupted.pth"
    interrupted = tmp_path / "interrupted.pth"
    resumed = tmp_path / "resumed.pth"

    assert train.main(_training_args(manifest, uninterrupted, 2)) == 0
    capsys.readouterr()
    assert train.main(_training_args(manifest, interrupted, 1)) == 0
    capsys.readouterr()
    assert train.main(_training_args(manifest, resumed, 2, interrupted)) == 0
    capsys.readouterr()

    continuous_state = torch.load(uninterrupted, map_location="cpu", weights_only=False)
    resumed_state = torch.load(resumed, map_location="cpu", weights_only=False)
    assert resumed_state["training_state"]["global_step"] == 2
    assert "optimizer" in resumed_state["training_state"]
    assert "rng" in resumed_state["training_state"]
    for name, expected in continuous_state["state_dict"].items():
        torch.testing.assert_close(resumed_state["state_dict"][name], expected)

    changed_recipe = _training_args(manifest, tmp_path / "changed.pth", 2, interrupted)
    changed_recipe.extend(["--learning-rate", "0.02"])
    assert train.main(changed_recipe) == 2
    assert "training identity mismatch" in capsys.readouterr().err

    already_complete = tmp_path / "already-complete.pth"
    assert train.main(_training_args(manifest, already_complete, 2, resumed)) == 0
    capsys.readouterr()
    complete_state = torch.load(already_complete, map_location="cpu", weights_only=False)
    assert complete_state["training_state"]["global_step"] == 2
