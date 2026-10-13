"""Export the reviewed API v1 contract as a deterministic JSON snapshot."""

from __future__ import annotations

import json
from pathlib import Path

from backend.api.app import create_app


def main() -> int:
    """Write the schema without opening the database or model runtime."""
    backend_root = Path(__file__).resolve().parents[1]
    app = create_app(backend_root / "runtime-data" / "db" / "contract.sqlite3")
    target = backend_root / "openapi-v1.json"
    target.write_text(
        json.dumps(
            app.openapi(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
