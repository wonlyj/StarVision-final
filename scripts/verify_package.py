"""Verify release cleanliness, required structure and checksum files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


FORBIDDEN_PARTS = {".git", ".claude", ".codex", ".agents", "__pycache__", ".pytest_cache", "node_modules", "runtime-data", "members"}
REQUIRED = ("backend", "frontend/dist/index.html", "orchestrator", "shared", "modules", "evaluation", "datasets", "models", "requirements.txt")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def release_paths(root: Path):
    """Walk package files without descending into external dataset junctions."""
    for directory, names, filenames in os.walk(root, topdown=True, followlinks=False):
        current = Path(directory)
        if current == root:
            names[:] = [name for name in names if name != "datasets"]
        for name in names:
            yield current / name
        for name in filenames:
            yield current / name


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--verify-checksums", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    errors: list[str] = []
    for name in REQUIRED:
        if not (root / name).exists():
            errors.append(f"missing required path: {name}")
    all_paths = list(release_paths(root))
    requirements = [path for path in all_paths if path.is_file() and path.name.startswith("requirements") and path.suffix == ".txt"]
    if requirements != [root / "requirements.txt"]:
        errors.append(f"expected exactly one requirements.txt, found {requirements}")
    for path in all_paths:
        relative_parts = set(path.relative_to(root).parts)
        if relative_parts & FORBIDDEN_PARTS:
            errors.append(f"forbidden path: {path.relative_to(root)}")
    historical = [
        path
        for path in all_paths
        if path.is_file() and path.suffix == ".py"
        if path.resolve() != Path(__file__).resolve()
        and (
            "first_round_evaluation" in path.read_text(encoding="utf-8", errors="ignore")
            or "second_round_evaluation" in path.read_text(encoding="utf-8", errors="ignore")
        )
    ]
    if historical:
        errors.append(f"historical evaluation dependency remains: {historical}")
    checksum_path = root / "SHA256SUMS.txt"
    if args.verify_checksums:
        if not checksum_path.is_file():
            errors.append("SHA256SUMS.txt is missing")
        else:
            for line in checksum_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                expected, relative = line.split("  ", 1)
                target = root / relative
                if not target.is_file() or sha256(target) != expected:
                    errors.append(f"checksum mismatch: {relative}")
    print(json.dumps({"root": str(root), "ok": not errors, "errors": errors}, ensure_ascii=True, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
