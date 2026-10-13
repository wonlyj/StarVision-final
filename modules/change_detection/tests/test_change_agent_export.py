import json
from pathlib import Path

import numpy as np

from modules.change_detection.scripts import export_change_agent_logits as exporter


def _write_ppm(path: Path, rgb: tuple[int, int, int]) -> None:
    path.write_bytes(
        b"P6\n2 2\n255\n" + bytes(rgb) * 4
    )


def test_preprocess_pair_resizes_in_hwc_and_normalizes(tmp_path):
    before = tmp_path / "before.ppm"
    after = tmp_path / "after.ppm"
    _write_ppm(before, (100, 100, 100))
    _write_ppm(after, (120, 120, 120))

    tensor_a, tensor_b = exporter.preprocess_pair(before, after, size=(4, 4))

    assert tensor_a.shape == (1, 3, 4, 4)
    assert tensor_b.shape == (1, 3, 4, 4)
    expected = (100.0 - 0.39073 * 255) / (0.15329 * 255)
    np.testing.assert_allclose(tensor_a[0, 0], expected, rtol=1e-5)


def test_export_preserves_raw_three_class_logits_and_resumes(tmp_path):
    before = tmp_path / "before.ppm"
    after = tmp_path / "after.ppm"
    _write_ppm(before, (100, 100, 100))
    _write_ppm(after, (120, 120, 120))
    output_jsonl = tmp_path / "teacher.jsonl"
    logits_dir = tmp_path / "logits"
    expected = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
    calls = []

    def predict(image_t1: Path, image_t2: Path) -> np.ndarray:
        calls.append((image_t1, image_t2))
        return expected.copy()

    records = [{"id": "sample", "image_t1": str(before), "image_t2": str(after)}]
    identity = {"teacher_checkpoint_sha256": "abc", "source_sha256": {"x.py": "def"}}

    first = exporter.export_records(
        records,
        predict,
        output_jsonl,
        logits_dir,
        identity,
    )
    second = exporter.export_records(
        records,
        predict,
        output_jsonl,
        logits_dir,
        identity,
    )
    changed_identity = {**identity, "teacher_checkpoint_sha256": "different"}
    third = exporter.export_records(
        records,
        predict,
        output_jsonl,
        logits_dir,
        changed_identity,
    )

    assert first == {"exported": 1, "reused": 0, "samples": 1}
    assert second == {"exported": 0, "reused": 1, "samples": 1}
    assert third == {"exported": 1, "reused": 0, "samples": 1}
    assert len(calls) == 2
    row = json.loads(output_jsonl.read_text(encoding="utf-8").strip())
    assert row["id"] == "sample"
    assert row["shape"] == [3, 2, 2]
    assert row["dtype"] == "float32"
    assert row["teacher_checkpoint_sha256"] == "different"
    saved = np.load(row["teacher_logits"], allow_pickle=False)
    np.testing.assert_array_equal(saved, expected)


def test_validate_logits_rejects_pseudo_binary_or_nonfinite_arrays():
    for invalid in (
        np.zeros((2, 2, 2), dtype=np.float32),
        np.full((3, 2, 2), np.nan, dtype=np.float32),
    ):
        try:
            exporter.validate_raw_logits(invalid, "sample")
        except ValueError:
            pass
        else:
            raise AssertionError("invalid teacher logits were accepted")
