"""Detect accidental drift in the frontend-facing API contract."""

from __future__ import annotations

import json
from pathlib import Path

from backend.api.app import create_app


def test_openapi_snapshot_matches_application_contract(tmp_path):
    """The committed schema changes only through an explicit regeneration."""
    app = create_app(tmp_path / "starvision.sqlite3")
    snapshot_path = Path(__file__).resolve().parents[1] / "openapi-v1.json"

    committed = json.loads(snapshot_path.read_text(encoding="utf-8"))
    runtime = app.openapi()
    schemas = runtime["components"]["schemas"]

    assert "original_filename" not in schemas["AssetReference"]["properties"]
    assert schemas["PersistedAssetReference"]["required"] == [
        "asset_id",
        "role",
        "original_filename",
    ]
    assert committed == runtime
    assert committed["info"]["version"] == "1.0.0"
    assert "/api/v1/modules/{module_name}/executions" in committed["paths"]
