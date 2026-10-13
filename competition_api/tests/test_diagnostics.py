"""Development trace opt-in, privacy, bounds and failure isolation."""

import json
import os
from pathlib import Path
import stat

from competition_api import diagnostics
from competition_api.model import StarVisionPredictor
from competition_api.protocol import PredictRequest


def request():
    return PredictRequest.model_validate({
        "protocol_version": "2.0", "request_id": "synthetic:trace",
        "item_id": "synthetic-trace", "question": "Which region changed?",
        "images": [{"asset_id": "a" * 32, "sha256": "b" * 64, "mime_type": "image/png"}],
        "response_constraint": {"type": "enum", "values": ["left", "right"]},
        "answer_type": "region_label",
    })


def test_traces_are_disabled_without_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "TRACE_DIR", tmp_path)
    diagnostics.capture_inference(request(), "left", "visual_qa")
    assert not (tmp_path / "private-inference-traces.jsonl").exists()


def test_enabled_trace_records_only_whitelisted_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "TRACE_DIR", tmp_path)
    (tmp_path / "diagnostics.enabled").touch()
    body = request()
    # Even if middleware attaches private attributes, the writer never dumps them.
    body.__dict__["authorization"] = "Bearer synthetic-private-credential"
    body.__dict__["api_key"] = "synthetic-private-credential"
    diagnostics.capture_inference(body, "left", "visual_qa", {"unknown_count": 0})
    path = tmp_path / "private-inference-traces.jsonl"
    text = path.read_text(encoding="utf-8")
    row = json.loads(text)
    assert row["question"] == body.question and row["answer"] == "left"
    assert row["grounding"] == {"unknown_count": 0}
    assert "authorization" not in row and "api_key" not in row
    assert "synthetic-private-credential" not in text
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_trace_row_limit_is_enforced(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "TRACE_DIR", tmp_path)
    monkeypatch.setattr(diagnostics, "MAX_TRACE_ROWS", 1)
    (tmp_path / "diagnostics.enabled").touch()
    diagnostics.capture_inference(request(), "left", "visual_qa")
    diagnostics.capture_inference(request(), "right", "visual_qa")
    rows = (tmp_path / "private-inference-traces.jsonl").read_text().splitlines()
    assert len(rows) == 1 and json.loads(rows[0])["answer"] == "left"


def test_full_100_questions_are_preserved_after_8_smoke_records(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "TRACE_DIR", tmp_path)
    (tmp_path / "diagnostics.enabled").touch()
    expected = []
    for run, count in (("smoke", 8), ("full", 100)):
        for index in range(count):
            item_id = f"development:{run}:{index}"
            body = request().model_copy(update={
                "item_id": item_id, "request_id": item_id + ":attempt:1",
            })
            diagnostics.capture_inference(body, "left", "visual_qa")
            expected.append(item_id)
    path = tmp_path / "private-inference-traces.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["item_id"] for row in rows] == expected
    assert sum(row["item_id"].startswith("development:full:") for row in rows) == 100
    assert all(row["question"] == request().question for row in rows)
    assert path.stat().st_size <= diagnostics.MAX_TRACE_BYTES


def test_trace_byte_limit_is_enforced(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "TRACE_DIR", tmp_path)
    monkeypatch.setattr(diagnostics, "MAX_TRACE_BYTES", 1)
    (tmp_path / "diagnostics.enabled").touch()
    diagnostics.capture_inference(request(), "left", "visual_qa")
    path = tmp_path / "private-inference-traces.jsonl"
    assert not path.exists() or path.stat().st_size == 0


def test_trace_filesystem_error_cannot_change_prediction(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "TRACE_DIR", tmp_path)
    (tmp_path / "diagnostics.enabled").touch()
    (tmp_path / "private-inference-traces.jsonl").mkdir()
    predictor = StarVisionPredictor.__new__(StarVisionPredictor)
    predictor._generate = lambda *args: "left"
    assert predictor.predict(request(), [Path("synthetic-image")]) == "left"


def test_inaccessible_marker_cannot_change_prediction(monkeypatch):
    def unavailable(_path):
        raise PermissionError("private details must not be logged")

    monkeypatch.setattr(Path, "is_file", unavailable)
    predictor = StarVisionPredictor.__new__(StarVisionPredictor)
    predictor._generate = lambda *args: "left"
    assert predictor.predict(request(), [Path("synthetic-image")]) == "left"
