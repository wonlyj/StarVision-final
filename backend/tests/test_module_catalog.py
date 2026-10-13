"""Public module capability contract tests."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier

from fastapi.testclient import TestClient
import pytest

from backend.api.app import create_app
from backend.application.task_service import TaskService
from backend.config import BackendSettings
from backend.domain.errors import InvalidModuleRequest
from backend.domain.module_catalog import MODULE_CATALOG, validate_direct_request
from backend.domain.models import WorkerHeartbeat


PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB"
    "AScY42YAAAAASUVORK5CYII="
)


EXPECTED_MODULES = {
    "change_detection",
    "change_captioning",
    "image_captioning",
    "visual_qa",
    "visual_grounding",
    "object_counting",
    "scene_classification",
    "semantic_segmentation",
}


def test_module_catalog_exposes_all_eight_capabilities_without_loading_models(
    tmp_path,
):
    """The browser can discover every deployed task through one contract."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        response = client.get("/api/v1/modules")

    assert response.status_code == 200
    items = response.json()["items"]
    assert {item["name"] for item in items} == EXPECTED_MODULES
    by_name = {item["name"]: item for item in items}
    assert by_name["change_detection"]["required_asset_roles"] == [
        "image_t1",
        "image_t2",
    ]
    assert by_name["visual_qa"]["required_parameters"] == ["question"]
    assert by_name["semantic_segmentation"]["result_artifact_kinds"] == [
        "segmentation_mask",
        "segmentation_preview",
        "segmentation_overlay",
    ]
    assert by_name["object_counting"]["result_artifact_kinds"] == [
        "counting_overlay",
    ]
    assert by_name["visual_grounding"]["result_artifact_kinds"] == [
        "grounding_overlay",
    ]
    assert set(by_name["change_detection"]["optional_parameters"]) == {
        "confidence_threshold",
    }
    assert set(by_name["visual_qa"]["optional_parameters"]) == {
        "language",
    }
    assert "counting_mode" not in by_name["object_counting"][
        "optional_parameters"
    ]
    assert by_name["scene_classification"]["optional_parameters"][
        "top_k"
    ]["default"] == 1
    assert by_name["change_detection"]["input_schema_version"] == "1.1"
    assert by_name["visual_qa"]["input_schema_version"] == "1.1"
    assert by_name["object_counting"]["input_schema_version"] == "1.2"
    assert by_name["scene_classification"]["input_schema_version"] == "1.1"
    assert by_name["object_counting"]["optional_parameters"][
        "attribute_filters"
    ]["properties"]["color"]["enum"] == [
        "red", "white", "blue", "black", "yellow", "green", "gray", "silver",
    ]
    assert all(item["runtime_state"] == "unloaded" for item in items)


def test_module_catalog_reports_loaded_module_from_recent_healthy_real_worker(
    tmp_path,
):
    """Only a trustworthy production heartbeat may claim a loaded module."""
    app = create_app(
        tmp_path / "starvision.sqlite3",
        BackendSettings(data_root=tmp_path, worker_freshness_seconds=15),
    )

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        app.state.store.record_worker_heartbeat(WorkerHeartbeat(
            worker_id="worker-real",
            status="idle",
            last_seen_at=datetime.now(timezone.utc).isoformat(),
            current_task_id=None,
            current_step_id=None,
            loaded_module="image_captioning",
            registry=tuple(EXPECTED_MODULES),
            version="1.0.0",
            code_identity="test",
            runtime_mode="real",
            artifact_paths_verified=True,
        ))

        modules = client.get("/api/v1/modules").json()["items"]

    by_name = {item["name"]: item for item in modules}
    assert by_name["image_captioning"]["runtime_state"] == "ready"


@pytest.mark.parametrize(
    ("status", "runtime_mode", "last_seen_at", "expected"),
    [
        ("idle", "real", lambda: datetime.now(timezone.utc).isoformat(), "ready"),
        ("busy", "real", lambda: datetime.now(timezone.utc).isoformat(), "busy"),
        (
            "busy",
            "real",
            lambda: (datetime.now(timezone.utc) - timedelta(seconds=16)).isoformat(),
            "unloaded",
        ),
        ("busy", "fake", lambda: datetime.now(timezone.utc).isoformat(), "unloaded"),
    ],
    ids=("ready", "busy", "stale", "fake"),
)
def test_runtime_summary_reuses_module_catalog_runtime_state(
    tmp_path,
    status,
    runtime_mode,
    last_seen_at,
    expected,
):
    """Both public status endpoints must interpret one heartbeat identically."""
    app = create_app(
        tmp_path / "starvision.sqlite3",
        BackendSettings(data_root=tmp_path, worker_freshness_seconds=15),
    )

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        app.state.store.record_worker_heartbeat(WorkerHeartbeat(
            worker_id="worker-runtime",
            status=status,
            last_seen_at=last_seen_at(),
            current_task_id="task-live" if status == "busy" else None,
            current_step_id="step-live" if status == "busy" else None,
            loaded_module="image_captioning",
            registry=tuple(EXPECTED_MODULES),
            version="1.0.0",
            code_identity="test",
            runtime_mode=runtime_mode,
            artifact_paths_verified=True,
        ))

        catalog = client.get("/api/v1/modules").json()["items"]
        runtime = client.get("/api/v1/runtime").json()["modules"]

    catalog_state = next(
        item["runtime_state"] for item in catalog
        if item["name"] == "image_captioning"
    )
    runtime_state = next(
        item["runtime_state"] for item in runtime
        if item["name"] == "image_captioning"
    )
    assert catalog_state == expected
    assert runtime_state == expected


@pytest.mark.parametrize(
    ("status", "runtime_mode", "last_seen_at"),
    [
        (
            "idle",
            "real",
            lambda: (datetime.now(timezone.utc) - timedelta(seconds=16)).isoformat(),
        ),
        ("error", "real", lambda: datetime.now(timezone.utc).isoformat()),
        ("stopping", "real", lambda: datetime.now(timezone.utc).isoformat()),
        ("idle", "fake", lambda: datetime.now(timezone.utc).isoformat()),
    ],
    ids=("stale", "error", "stopping", "runtime-mode-mismatch"),
)
def test_module_catalog_does_not_claim_loaded_module_from_unready_worker(
    tmp_path,
    status,
    runtime_mode,
    last_seen_at,
):
    """Stale, unhealthy, or non-production workers are not loaded evidence."""
    app = create_app(
        tmp_path / "starvision.sqlite3",
        BackendSettings(data_root=tmp_path, worker_freshness_seconds=15),
    )

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        app.state.store.record_worker_heartbeat(WorkerHeartbeat(
            worker_id="worker-unready",
            status=status,
            last_seen_at=last_seen_at(),
            current_task_id=None,
            current_step_id=None,
            loaded_module="image_captioning",
            registry=tuple(EXPECTED_MODULES),
            version="1.0.0",
            code_identity="test",
            runtime_mode=runtime_mode,
            artifact_paths_verified=True,
        ))

        modules = client.get("/api/v1/modules").json()["items"]

    by_name = {item["name"]: item for item in modules}
    assert by_name["image_captioning"]["runtime_state"] == "unloaded"


def test_unknown_module_is_hidden_behind_stable_error(tmp_path):
    """A made-up module name cannot become a dynamic import path."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        response = client.get("/api/v1/modules/not-a-real-module")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "MODULE_NOT_FOUND"


def test_direct_scene_classification_uses_the_shared_async_task_contract(
    tmp_path,
):
    """A direct module call is validated, persisted, and queued like chat work."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        client.post("/api/v1/sessions", json={})
        asset_id = client.post(
            "/api/v1/assets",
            files={"file": ("area.png", PNG_1X1, "image/png")},
        ).json()["asset_id"]
        response = client.post(
            "/api/v1/modules/scene_classification/executions",
            json={
                "client_request_id": "scene-1",
                "content": "识别这张遥感影像中的场景",
                "assets": [{"asset_id": asset_id, "role": "image"}],
                "parameters": {"top_k": 3},
            },
        )

        assert response.status_code == 202
        accepted = response.json()
        assert response.headers["location"].endswith(accepted["task_id"])
        snapshot = client.get(accepted["snapshot_url"]).json()
        replayed = client.post(
            "/api/v1/modules/scene_classification/executions",
            json={
                "client_request_id": "scene-1",
                "content": "识别这张遥感影像中的场景",
                "assets": [{"asset_id": asset_id, "role": "image"}],
                "parameters": {"top_k": 3},
            },
        )
        conversations = client.get("/api/v1/conversations").json()["items"]

    assert snapshot["state"] == "queued"
    assert snapshot["source"] == "module_execution"
    assert snapshot["content"] == "识别这张遥感影像中的场景"
    assert snapshot["requested_module"] == "scene_classification"
    assert snapshot["parameters"] == {"top_k": 3}
    assert replayed.status_code == 202
    assert replayed.json()["task_id"] == accepted["task_id"]
    assert len(conversations) == 1


def test_concurrent_implicit_module_replays_share_task_and_conversation(
    tmp_path,
    monkeypatch,
):
    """Concurrent first submissions converge on one idempotent task graph."""
    app = create_app(
        tmp_path / "starvision.sqlite3",
        BackendSettings(
            data_root=tmp_path,
            allow_development_session_header=True,
            allowed_origins=("http://testserver",),
        ),
    )
    barrier = Barrier(2)
    original = TaskService.find_module_replay

    def synchronized_lookup(self, *args, **kwargs):
        replayed = original(self, *args, **kwargs)
        if replayed is None:
            barrier.wait(timeout=2)
        return replayed

    monkeypatch.setattr(
        TaskService,
        "find_module_replay",
        synchronized_lookup,
    )
    headers = {
        "Origin": "http://testserver",
        "X-Session-ID": "session-module-race",
    }
    with TestClient(app, headers=headers) as client:
        asset_id = client.post(
            "/api/v1/assets",
            files={"file": ("area.png", PNG_1X1, "image/png")},
        ).json()["asset_id"]
        body = {
            "client_request_id": "scene-race-1",
            "assets": [{"asset_id": asset_id, "role": "image"}],
            "parameters": {"top_k": 3},
        }
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(
                lambda _index: client.post(
                    "/api/v1/modules/scene_classification/executions",
                    json=body,
                ),
                range(2),
            ))
        conversations = client.get("/api/v1/conversations").json()["items"]

    assert [response.status_code for response in responses] == [202, 202]
    assert len({response.json()["task_id"] for response in responses}) == 1
    assert len(conversations) == 1


def test_direct_module_rejects_undeclared_paths_and_wrong_asset_roles(tmp_path):
    """The explicit tool interface cannot become a server path escape hatch."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        client.post("/api/v1/sessions", json={})
        asset_id = client.post(
            "/api/v1/assets",
            files={"file": ("area.png", PNG_1X1, "image/png")},
        ).json()["asset_id"]
        response = client.post(
            "/api/v1/modules/change_detection/executions",
            json={
                "client_request_id": "unsafe-1",
                "assets": [{"asset_id": asset_id, "role": "image"}],
                "parameters": {"image_t1": "../private/file.png"},
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_ASSET_ROLE"


def test_object_counting_rejects_unsupported_color_filter(tmp_path):
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        client.post("/api/v1/sessions", json={})
        asset_id = client.post(
            "/api/v1/assets",
            files={"file": ("area.png", PNG_1X1, "image/png")},
        ).json()["asset_id"]
        response = client.post(
            "/api/v1/modules/object_counting/executions",
            json={
                "client_request_id": "unsupported-color-1",
                "assets": [{"asset_id": asset_id, "role": "image"}],
                "parameters": {
                    "object_type": "vehicle",
                    "attribute_filters": {"color": "pink"},
                },
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_MODULE_PARAMETERS"


def test_object_counting_accepts_normalized_region_bbox(tmp_path):
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        session_id = client.post("/api/v1/sessions", json={}).json()["session_id"]
        asset_id = client.post(
            "/api/v1/assets",
            files={"file": ("area.png", PNG_1X1, "image/png")},
        ).json()["asset_id"]
        response = client.post(
            "/api/v1/modules/object_counting/executions",
            json={
                "session_id": session_id,
                "client_request_id": "region-bbox-1",
                "assets": [{"asset_id": asset_id, "role": "image"}],
                "parameters": {
                    "object_type": "vehicle",
                    "region_bbox": [0.0, 0.25, 0.75, 1.0],
                },
            },
        )

    assert response.status_code == 202


def test_object_counting_normalizes_chinese_object_type_before_queueing(
    tmp_path,
):
    """Chinese UI labels become detector-facing canonical labels."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        client.post("/api/v1/sessions", json={})
        asset_id = client.post(
            "/api/v1/assets",
            files={"file": ("area.png", PNG_1X1, "image/png")},
        ).json()["asset_id"]
        response = client.post(
            "/api/v1/modules/object_counting/executions",
            json={
                "client_request_id": "count-zh-vehicle-1",
                "assets": [{"asset_id": asset_id, "role": "image"}],
                "parameters": {"object_type": "车辆"},
            },
        )
        snapshot = client.get(response.json()["snapshot_url"]).json()

    assert response.status_code == 202
    assert snapshot["parameters"]["object_type"] == "vehicle"


def test_object_counting_catalog_versions_region_contract(tmp_path):
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app) as client:
        modules = client.get("/api/v1/modules").json()["items"]

    counting = next(item for item in modules if item["name"] == "object_counting")
    assert counting["input_schema_version"] == "1.2"
    assert counting["output_schema_version"] == "1.1"


def test_object_counting_rejects_manual_counting_mode(tmp_path):
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        session_id = client.post("/api/v1/sessions", json={}).json()["session_id"]
        asset_id = client.post(
            "/api/v1/assets",
            files={"file": ("area.png", PNG_1X1, "image/png")},
        ).json()["asset_id"]
        response = client.post(
            "/api/v1/modules/object_counting/executions",
            json={
                "session_id": session_id,
                "client_request_id": "bbox-overall-1",
                "assets": [{"asset_id": asset_id, "role": "image"}],
                "parameters": {
                    "object_type": "vehicle",
                    "counting_mode": "overall",
                    "region_bbox": [0.0, 0.0, 0.5, 0.5],
                },
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_MODULE_PARAMETERS"


def test_object_counting_rejects_non_finite_bbox_at_api_boundary():
    with pytest.raises(InvalidModuleRequest):
        validate_direct_request(
            MODULE_CATALOG["object_counting"],
            (("asset-1", "image"),),
            {
                "object_type": "vehicle",
                "region_bbox": [0.0, 0.0, float("nan"), 1.0],
            },
        )


def test_object_counting_rejects_invalid_region_bbox(tmp_path):
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        session_id = client.post("/api/v1/sessions", json={}).json()["session_id"]
        asset_id = client.post(
            "/api/v1/assets",
            files={"file": ("area.png", PNG_1X1, "image/png")},
        ).json()["asset_id"]
        response = client.post(
            "/api/v1/modules/object_counting/executions",
            json={
                "session_id": session_id,
                "client_request_id": "invalid-region-bbox-1",
                "assets": [{"asset_id": asset_id, "role": "image"}],
                "parameters": {
                    "object_type": "vehicle",
                    "region_bbox": [0.75, 0.25, 0.50, 1.0],
                },
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_MODULE_PARAMETERS"
