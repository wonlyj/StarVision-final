"""HTTP-to-Worker end-to-end behavior with the non-CUDA executor."""

from __future__ import annotations

import base64

from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.worker.fake_executor import FakeTaskExecutor
from backend.worker.result_adapter import ResultAdapter
from backend.worker.task_worker import TaskWorker


PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB"
    "AScY42YAAAAASUVORK5CYII="
)


def test_semantic_segmentation_task_finishes_with_downloadable_artifact(
    tmp_path,
):
    """The public flow never returns the module's large Base64 mask."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        client.post("/api/v1/sessions", json={})
        asset_id = client.post(
            "/api/v1/assets",
            files={"file": ("area.png", PNG_1X1, "image/png")},
        ).json()["asset_id"]
        accepted = client.post(
            "/api/v1/modules/semantic_segmentation/executions",
            json={
                "client_request_id": "segmentation-1",
                "assets": [{"asset_id": asset_id, "role": "image"}],
                "parameters": {},
            },
        ).json()
        worker = TaskWorker(
            app.state.store,
            app.state.asset_service,
            FakeTaskExecutor(ResultAdapter(app.state.artifact_service)),
            heartbeat_seconds=0.01,
        )

        assert worker.run_once() is True
        snapshot = client.get(accepted["snapshot_url"])

        assert snapshot.status_code == 200
        body = snapshot.json()
        assert body["state"] == "completed"
        assert body["plan"][0]["module_name"] == "semantic_segmentation"
        assert "base64" not in snapshot.text.lower()
        artifact = body["result"]["results"][0]["artifacts"][0]
        metadata = client.get(
            f"/api/v1/artifacts/{artifact['artifact_id']}"
        )
        content = client.get(artifact["download_url"])

    assert metadata.status_code == 200
    assert metadata.json()["sha256"] == artifact["sha256"]
    assert content.status_code == 200
    assert content.content == PNG_1X1
    assert content.headers["etag"] == f'"{artifact["sha256"]}"'
