"""Protocol and concurrency tests use synthetic assets, never official answers."""

import hashlib
import json
from pathlib import Path
import threading

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from competition_api.app import create_app
from competition_api.assets import AssetStore
from competition_api.protocol import APIError, PredictRequest, normalize_answer, prompt_for_request


TOKEN = "synthetic-test-key-" + "x" * 32
HEADERS = {"Authorization": "Bearer " + TOKEN}


@pytest.fixture
def package(tmp_path):
    (tmp_path / "assets").mkdir()
    entries = []
    for i, color in enumerate(("red", "blue")):
        path = tmp_path / "assets" / (str(i) * 32)
        with Image.new("RGB", (100, 80), color) as image:
            image.save(path, format="PNG")
        data = path.read_bytes()
        entries.append({"asset_id": path.name, "sha256": hashlib.sha256(data).hexdigest(), "mime_type": "image/png", "size": len(data)})
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "rsu-sealed-images-v1", "dataset_id": "synthetic-dataset", "assets": entries}), encoding="utf-8")
    return tmp_path, entries


def body(package, kind="enum", two=False):
    _, entries = package
    constraints = {"enum": {"values": ["Yes", "No"]}, "single_choice": {"values": ["A", "B"]}, "integer": {"minimum": 0}, "short_text": {}, "bbox": {"coordinate_format": "pixel_xyxy", "length": 4}}
    request = {"protocol_version": "2.0", "request_id": "synthetic:1", "item_id": "synthetic-item", "question": "Synthetic question", "images": [{k: e[k] for k in ("asset_id", "sha256", "mime_type")} for e in entries[:2 if two else 1]], "response_constraint": {"type": kind, **constraints[kind]}, "answer_type": "bbox" if kind == "bbox" else "short_text"}
    if kind == "single_choice":
        request["choices"] = {"A": "one", "B": "two"}
    if kind == "bbox":
        request.update(image_width=100, image_height=80)
    return request


class SyntheticPredictor:
    ready = True
    def __init__(self, config):
        self.answer = "Yes"
        self.paths = []
    def predict(self, request, paths):
        self.paths = paths
        return self.answer
    def close(self):
        self.ready = False


def app_for(package, **options):
    return create_app(package[0], Path("unused"), TOKEN, predictor_factory=SyntheticPredictor, **options)


def test_auth_health_and_echo(package):
    with TestClient(app_for(package)) as client:
        assert client.get("/healthz").status_code == 401
        assert client.get("/healthz", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/healthz", headers=HEADERS).json() == {"status": "ready", "protocol_version": "2.0", "dataset_id": "synthetic-dataset"}
        result = client.post("/v1/predict", json=body(package), headers=HEADERS)
        assert result.status_code == 200
        assert result.json() == {"protocol_version": "2.0", "request_id": "synthetic:1", "item_id": "synthetic-item", "answer": "Yes"}


@pytest.mark.parametrize("kind,answer", [("enum", "Yes"), ("single_choice", "B"), ("integer", "3"), ("short_text", "building"), ("bbox", [10, 8, 50, 40])])
def test_answer_types_and_double_image_order(package, kind, answer):
    with TestClient(app_for(package)) as client:
        client.app.state.predictor.answer = answer
        request = body(package, kind, two=kind != "bbox")
        response = client.post("/v1/predict", json=request, headers=HEADERS)
        assert response.status_code == 200
        assert response.json()["answer"] == answer
        assert [p.name for p in client.app.state.predictor.paths] == [image["asset_id"] for image in request["images"]]


@pytest.mark.parametrize("kind,answer", [("enum", "Maybe"), ("single_choice", "two"), ("integer", 3), ("integer", "three"), ("integer", "-1"), ("bbox", [0, 0, 1, float('nan')]), ("bbox", [50, 0, 20, 10]), ("bbox", [0, 0, 101, 80])])
def test_invalid_answers_are_errors_not_guesses(package, kind, answer):
    with TestClient(app_for(package)) as client:
        client.app.state.predictor.answer = answer
        response = client.post("/v1/predict", json=body(package, kind), headers=HEADERS)
        assert response.status_code == 502
        assert response.json() == {"error": "invalid_model_answer"}


def test_metadata_tampering_and_disk_changes(package):
    with TestClient(app_for(package)) as client:
        request = body(package)
        request["images"][0]["sha256"] = "f" * 64
        assert client.post("/v1/predict", json=request, headers=HEADERS).status_code == 422
        path = package[0] / "assets" / package[1][0]["asset_id"]
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        response = client.post("/v1/predict", json=body(package), headers=HEADERS)
        assert response.status_code == 422
        assert response.json()["error"] == "asset_sha256_mismatch"


def test_bad_request_and_body_limit(package):
    with TestClient(app_for(package)) as client:
        request = body(package)
        request["images"][0]["asset_id"] = "../secret"
        assert client.post("/v1/predict", json=request, headers=HEADERS).status_code == 400
        response = client.post("/v1/predict", content=b"x" * 131073, headers={**HEADERS, "Content-Type": "application/json"})
        assert response.status_code == 413
        assert client.post("/v1/predict", content="{}", headers=HEADERS).status_code == 415


def test_health_responsive_while_busy(package):
    started = threading.Event()
    release = threading.Event()
    with TestClient(app_for(package)) as client:
        def blocked(request, paths):
            started.set()
            release.wait(5)
            return "Yes"
        client.app.state.predictor.predict = blocked
        result = []
        thread = threading.Thread(target=lambda: result.append(client.post("/v1/predict", json=body(package), headers=HEADERS)))
        thread.start()
        assert started.wait(2)
        try:
            assert client.get("/healthz", headers=HEADERS).status_code == 200
            assert client.post("/v1/predict", json=body(package), headers=HEADERS).status_code == 503
        finally:
            release.set()
            thread.join(5)
        assert result[0].status_code == 200


def test_timeout_does_not_release_gpu_lock(package):
    release = threading.Event()
    with TestClient(app_for(package, timeout_seconds=0.02)) as client:
        def blocked(request, paths):
            release.wait(5)
            return "Yes"
        client.app.state.predictor.predict = blocked
        try:
            response = client.post("/v1/predict", json=body(package), headers=HEADERS)
            assert response.status_code == 504
            assert client.app.state.slot.locked()
            assert client.get("/healthz", headers=HEADERS).status_code == 503
            assert client.post("/v1/predict", json=body(package), headers=HEADERS).status_code == 503
        finally:
            release.set()


def test_prompt_preserves_choices_constraints_and_temporal_order(package):
    request = PredictRequest.model_validate(body(package, "single_choice", two=True))
    prompt = prompt_for_request(request)
    assert "before" in prompt and "after" in prompt
    assert "A: one" in prompt and "B: two" in prompt
    assert "option identifier" in prompt


def test_startup_checks_every_asset(package):
    path = package[0] / "assets" / package[1][0]["asset_id"]
    path.write_bytes(b"broken")
    with pytest.raises(ValueError):
        with TestClient(app_for(package)):
            pass


def test_constraints_allow_only_valid_token_paths_including_shared_prefixes():
    from competition_api.model import allowed_answer_tokens
    class Tokenizer:
        def encode(self, value, add_special_tokens):
            return {"A": [1], "AB": [1, 2], "C": [3]}[value]
    class Tokens(list):
        def __getitem__(self, index):
            value = super().__getitem__(index)
            return Tokens(value) if isinstance(index, slice) else value
        def tolist(self):
            return list(self)
    constraint, length = allowed_answer_tokens(Tokenizer(), ["A", "AB", "C"], 2, [9, 10])
    assert constraint(0, Tokens([99, 98])) == [1, 3]
    assert constraint(0, Tokens([99, 98, 1])) == [2, 9, 10]
    assert constraint(0, Tokens([99, 98, 1, 2])) == [9, 10]
    with pytest.raises(RuntimeError):
        constraint(0, Tokens([99, 98, 4]))
    assert length == 3


def test_runtime_failure_is_private_and_marks_service_unready(package):
    with TestClient(app_for(package)) as client:
        def fail(request, paths):
            raise RuntimeError("private path and secret details")
        client.app.state.predictor.predict = fail
        response = client.post("/v1/predict", json=body(package), headers=HEADERS)
        assert response.status_code == 500
        assert response.json() == {"error": "inference_failed"}
        assert client.get("/healthz", headers=HEADERS).status_code == 503


def test_grounding_converts_normalized_coordinates_and_checks_original_dimensions(package):
    from competition_api.model import StarVisionPredictor
    predictor = StarVisionPredictor.__new__(StarVisionPredictor)
    predictor._ground = lambda path, question: [0.1, 0.2, 0.5, 0.8]
    request = PredictRequest.model_validate(body(package, "bbox"))
    path = package[0] / "assets" / package[1][0]["asset_id"]
    assert predictor.predict(request, [path]) == [10.0, 16.0, 50.0, 64.0]
    mismatched = request.model_copy(update={"image_width": 200})
    with pytest.raises(APIError, match="image_dimensions_mismatch"):
        predictor.predict(mismatched, [path])
