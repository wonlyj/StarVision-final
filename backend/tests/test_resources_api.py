"""Session, conversation, and image asset HTTP behavior."""

from __future__ import annotations

import base64

from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.domain.models import TaskState


PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB"
    "AScY42YAAAAASUVORK5CYII="
)


def test_cookie_session_owns_conversations_and_uploaded_assets(tmp_path):
    """Browser resources stay reachable through an HttpOnly session cookie."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        session = client.post(
            "/api/v1/sessions",
            json={"client_name": "starvision-web", "locale": "zh-CN"},
        )
        assert session.status_code == 201
        assert "HttpOnly" in session.headers["set-cookie"]

        conversation = client.post(
            "/api/v1/conversations",
            json={"title": "港口变化分析"},
        )
        assert conversation.status_code == 201
        conversation_id = conversation.json()["conversation_id"]

        uploaded = client.post(
            "/api/v1/assets",
            data={"purpose": "inference"},
            files={"file": ("../area.png", PNG_1X1, "image/png")},
        )
        assert uploaded.status_code == 201
        asset = uploaded.json()
        assert asset["status"] == "ready"
        assert asset["original_filename"] == "area.png"
        assert asset["media_type"] == "image/png"
        assert asset["width"] == 1
        assert asset["height"] == 1
        assert len(asset["sha256"]) == 64
        assert "storage" not in asset

        detail = client.get(f"/api/v1/assets/{asset['asset_id']}")
        assert detail.status_code == 200
        assert detail.json()["asset_id"] == asset["asset_id"]

        preview = client.get(asset["preview_url"])
        assert preview.status_code == 200
        assert preview.headers["content-type"].startswith("image/jpeg")
        assert preview.content.startswith(b"\xff\xd8")

        submitted = client.post(
            f"/api/v1/conversations/{conversation_id}/messages",
            json={
                "content": "描述这张影像",
                "assets": [{"asset_id": asset["asset_id"], "role": "image"}],
                "client_request_id": "message-1",
            },
        )
        assert submitted.status_code == 202
        messages = client.get(
            f"/api/v1/conversations/{conversation_id}/messages"
        ).json()["items"]
        assert [(item["role"], item["content"]) for item in messages] == [
            ("user", "描述这张影像"),
        ]
        assert messages[0]["assets"] == [{
            "asset_id": asset["asset_id"],
            "role": "image",
            "original_filename": "area.png",
        }]

        conversations = client.get("/api/v1/conversations")
        assert conversations.status_code == 200
        assert conversations.json()["items"][0]["conversation_id"] == (
            conversation_id
        )


def test_asset_is_not_visible_to_another_session(tmp_path):
    """Knowing an asset ID is insufficient to read another session's image."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as owner:
        owner.post("/api/v1/sessions", json={})
        uploaded = owner.post(
            "/api/v1/assets",
            data={"purpose": "inference"},
            files={"file": ("area.png", PNG_1X1, "image/png")},
        ).json()

    with TestClient(app, headers={"Origin": "http://testserver"}) as stranger:
        stranger.post("/api/v1/sessions", json={})
        response = stranger.get(f"/api/v1/assets/{uploaded['asset_id']}")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "ASSET_NOT_FOUND"


def test_invalid_image_content_is_rejected_and_not_persisted(tmp_path):
    """A declared image MIME type does not bypass actual decoding."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        client.post("/api/v1/sessions", json={})
        response = client.post(
            "/api/v1/assets",
            data={"purpose": "inference"},
            files={"file": ("fake.png", b"not an image", "image/png")},
        )

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"


def test_revoking_session_cancels_its_queued_tasks(tmp_path):
    """Session deletion closes the task authority boundary atomically."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        session = client.post("/api/v1/sessions", json={}).json()
        conversation = client.post(
            "/api/v1/conversations",
            json={"title": "待取消任务"},
        ).json()
        task = client.post(
            f"/api/v1/conversations/{conversation['conversation_id']}/messages",
            json={
                "content": "介绍系统能力",
                "assets": [],
                "client_request_id": "revoke-task-1",
            },
        ).json()

        response = client.delete("/api/v1/sessions/current")

        assert response.status_code == 204
        cancelled = app.state.store.get_task(
            session["session_id"],
            task["task_id"],
        )
        assert cancelled.state is TaskState.CANCELLED
        assert app.state.store.list_events(
            session["session_id"],
            task["task_id"],
        )[-1].data["reason"] == "session_revoked"


def test_conversation_list_uses_opaque_cursor_pages(tmp_path):
    """Conversation pagination returns non-overlapping opaque pages."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        client.post("/api/v1/sessions", json={})
        for title in ("first", "second", "third"):
            client.post("/api/v1/conversations", json={"title": title})

        first_page = client.get(
            "/api/v1/conversations",
            params={"limit": 2},
        ).json()
        second_page = client.get(
            "/api/v1/conversations",
            params={"limit": 2, "cursor": first_page["next_cursor"]},
        ).json()

    assert first_page["has_more"] is True
    assert len(first_page["items"]) == 2
    assert second_page["has_more"] is False
    assert len(second_page["items"]) == 1
    all_ids = {
        item["conversation_id"]
        for item in first_page["items"] + second_page["items"]
    }
    assert len(all_ids) == 3

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        client.post("/api/v1/sessions", json={})
        invalid = client.get(
            "/api/v1/conversations",
            params={"cursor": "not-a-cursor"},
        )
    assert invalid.status_code == 400
    assert invalid.json()["error"]["code"] == "INVALID_CURSOR"


def test_cookie_write_without_origin_is_rejected(tmp_path):
    """A browser cookie alone cannot authorize a mutation without Origin."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app) as client:
        client.post("/api/v1/sessions", json={})
        response = client.post(
            "/api/v1/conversations",
            json={"title": "blocked"},
        )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "ORIGIN_REQUIRED"
