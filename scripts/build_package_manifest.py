"""Generate flat package manifest and SHA256SUMS without following dataset links."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            value.update(block)
    return value.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    root = Path(args.root).resolve()
    excluded = {root / "PACKAGE_MANIFEST.json", root / "SHA256SUMS.txt"}
    files: list[Path] = []
    for directory, names, filenames in os.walk(root, topdown=True, followlinks=False):
        current = Path(directory)
        if current == root:
            names[:] = [name for name in names if name != "datasets"]
        names[:] = [name for name in names if name not in {"__pycache__", ".pytest_cache", ".tmp"}]
        if current == root / "evaluation" / "logs":
            names[:] = []
            filenames[:] = []
        elif current in {
            root / "evaluation" / "manifests",
            root / "evaluation" / "results",
        }:
            names[:] = []
            filenames[:] = [name for name in filenames if name == "README.md"]
        elif current == root / "evaluation":
            filenames[:] = [
                name for name in filenames
                if name != "artifact-inventory.json"
            ]
        files.extend(current / name for name in filenames if current / name not in excluded)
    dataset_readme = root / "datasets" / "README.md"
    if dataset_readme.is_file():
        files.append(dataset_readme)
    files.sort()
    rows = [{"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": digest(path)} for path in files]
    (root / "PACKAGE_MANIFEST.json").write_text(json.dumps({"schema_version": "starvision-package/v1", "file_count": len(rows), "total_bytes": sum(row["bytes"] for row in rows), "files": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "SHA256SUMS.txt").write_text("".join(f"{row['sha256']}  {row['path']}\n" for row in rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
