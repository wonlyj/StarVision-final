"""Content-addressed stage state for resumable training runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence


def mark_complete(output_dir: Path, identity: Mapping[str, object], artifacts: Mapping[str, bytes]) -> None:
    """Atomically write artifacts, identity hashes, then the completion marker."""
    output_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name, content in artifacts.items():
        target = output_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(target)
        hashes[name] = hashlib.sha256(content).hexdigest()
    _write_json(output_dir / "stage_identity.json", {"identity": dict(identity), "artifacts": hashes})
    _write_json(output_dir / "COMPLETE.json", {"complete": True})


def is_reusable(output_dir: Path, identity: Mapping[str, object], required_artifacts: Sequence[str]) -> bool:
    """Return true only for a complete, identity-bound, hash-valid stage."""
    try:
        complete = json.loads((output_dir / "COMPLETE.json").read_text(encoding="utf-8"))
        document = json.loads((output_dir / "stage_identity.json").read_text(encoding="utf-8"))
        if complete != {"complete": True} or document.get("identity") != dict(identity):
            return False
        hashes = document.get("artifacts", {})
        for name in required_artifacts:
            content = (output_dir / name).read_bytes()
            if hashes.get(name) != hashlib.sha256(content).hexdigest():
                return False
        return True
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _write_json(path: Path, document: Mapping[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
