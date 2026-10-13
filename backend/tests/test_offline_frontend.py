from __future__ import annotations

from fastapi.testclient import TestClient

from backend.api.app import create_app


def test_prebuilt_frontend_is_served_without_node_runtime(tmp_path) -> None:
    frontend_dist = tmp_path / "dist"
    (frontend_dist / "assets").mkdir(parents=True)
    (frontend_dist / "index.html").write_text(
        '<!doctype html><div id="root">offline frontend</div>',
        encoding="utf-8",
    )
    (frontend_dist / "assets" / "app.js").write_text(
        "window.STARVISION_OFFLINE = true;",
        encoding="utf-8",
    )
    app = create_app(
        tmp_path / "runtime" / "starvision.sqlite3",
        frontend_dist=frontend_dist,
    )

    with TestClient(app) as client:
        assert client.get("/").text.endswith('</div>')
        assert "offline frontend" in client.get("/workbench").text
        assert "STARVISION_OFFLINE" in client.get("/assets/app.js").text
        assert client.get("/api/v1/health/live").json() == {"status": "ok"}
        assert client.get("/api/v1/not-a-real-route").status_code == 404
        assert client.get("/openapi.json").status_code == 404
