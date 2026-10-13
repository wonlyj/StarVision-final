"""Manifest-bound local image access; no remote image downloads."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat

from competition_api.protocol import APIError, ImageReference


class AssetStore:
    def __init__(self, package: Path):
        package = package.expanduser().resolve()
        manifest = package / "manifest.json"
        self.asset_dir = package / "assets"
        if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("invalid manifest.json")
        if self.asset_dir.is_symlink() or not self.asset_dir.is_dir():
            raise ValueError("invalid assets directory")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data.get("format") != "rsu-sealed-images-v1":
            raise ValueError("unsupported manifest format")
        self.dataset_id = data.get("dataset_id")
        if not isinstance(self.dataset_id, str) or not 0 < len(self.dataset_id) <= 128:
            raise ValueError("invalid dataset_id")
        assets = data.get("assets")
        if not isinstance(assets, list) or not assets:
            raise ValueError("empty asset manifest")
        self.entries = {}
        for entry in assets:
            ref = ImageReference.model_validate({k: entry[k] for k in ("asset_id", "sha256", "mime_type")})
            size = entry.get("size")
            if type(size) is not int or not 0 < size <= 256 * 1024 * 1024:
                raise ValueError("invalid asset size")
            if ref.asset_id in self.entries:
                raise ValueError("duplicate asset_id")
            info = (self.asset_dir / ref.asset_id).lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size != size:
                raise ValueError("missing or invalid asset file")
            self.entries[ref.asset_id] = entry

    def verified_path(self, ref: ImageReference) -> Path:
        entry = self.entries.get(ref.asset_id)
        if not entry or any(entry[k] != getattr(ref, k) for k in ("sha256", "mime_type")):
            raise APIError(422, "asset_metadata_mismatch")
        path = self.asset_dir / ref.asset_id
        digest = hashlib.sha256()
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(fd, "rb") as handle:
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size != entry["size"]:
                    raise APIError(422, "asset_size_mismatch")
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
        except OSError:
            raise APIError(422, "asset_unavailable") from None
        if digest.hexdigest() != ref.sha256:
            raise APIError(422, "asset_sha256_mismatch")
        return path

    def verify_all(self) -> None:
        for entry in self.entries.values():
            self.verified_path(ImageReference.model_validate({k: entry[k] for k in ("asset_id", "sha256", "mime_type")}))
