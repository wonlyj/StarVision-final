"""Bounded-memory, resumable visual-token cache storage for R0.5."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import uuid
from typing import Any, Iterable

import torch


FORMAT_VERSION = "flood-qwen-visual-cache-v2"
INDEX_NAME = "index.json"
_HASH_CHUNK_BYTES = 1024 * 1024


def stream_sha256(path: Path) -> str:
    """Hash a file without materialising its contents in host RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(_HASH_CHUNK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json_write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(document, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class FeatureCacheWriter:
    """Append validated float16 records to small cache shards and persist progress."""

    def __init__(self, root: Path, *, manifest_sha256: str, base_model_id: str, shard_size: int = 32) -> None:
        if shard_size <= 0:
            raise ValueError("shard_size must be positive")
        self.root = Path(root)
        self.index_path = self.root / INDEX_NAME
        self.manifest_sha256 = str(manifest_sha256)
        self.base_model_id = str(base_model_id)
        self.shard_size = int(shard_size)
        self._buffer: dict[str, dict[str, Any]] = {}
        self._entries: list[dict[str, Any]] = []
        self._record_ids: set[str] = set()
        self._feature_dim: int | None = None
        self._complete = False
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "shards").mkdir(exist_ok=True)
        if self.index_path.exists():
            self._restore_existing_index()

    @property
    def record_ids(self) -> set[str]:
        return set(self._record_ids)

    def is_complete_for(self, sample_ids: Iterable[str]) -> bool:
        return self._complete and self._record_ids == set(sample_ids)

    def add(self, sample_id: str, record: dict[str, Any]) -> bool:
        if sample_id in self._record_ids:
            return False
        normalised = self._normalise_record(record)
        self._buffer[sample_id] = normalised
        self._record_ids.add(sample_id)
        if len(self._buffer) >= self.shard_size:
            self.flush()
        return True

    def flush(self) -> None:
        if not self._buffer:
            return
        shard_id = len(self._entries)
        relative_path = Path("shards") / f"shard-{shard_id:06d}.pt"
        destination = self.root / relative_path
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        torch.save({"records": self._buffer}, temporary)
        digest = stream_sha256(temporary)
        os.replace(temporary, destination)
        self._entries.append({
            "path": relative_path.as_posix(),
            "sha256": digest,
            "sample_ids": list(self._buffer),
        })
        self._buffer = {}
        self._complete = False
        self._write_index()

    def finalize(self, *, expected_sample_ids: Iterable[str] | None = None) -> None:
        self.flush()
        if not self._record_ids:
            raise ValueError("feature cache cannot be empty")
        if expected_sample_ids is not None and self._record_ids != set(expected_sample_ids):
            raise ValueError("feature cache does not cover exactly the frozen manifest records")
        self._complete = True
        self._write_index()

    def _restore_existing_index(self) -> None:
        document = _read_index(self.index_path)
        if document.get("format_version") != FORMAT_VERSION:
            raise ValueError("legacy feature cache v1 is not supported; rebuild the R0.5 cache")
        for key, expected in (("manifest_sha256", self.manifest_sha256), ("base_model_id", self.base_model_id), ("shard_size", self.shard_size)):
            if document.get(key) != expected:
                raise ValueError(f"existing feature cache {key} does not match the requested cache")
        entries = document.get("shards")
        if not isinstance(entries, list):
            raise ValueError("feature cache index is missing shards")
        for entry in entries:
            _validate_entry(entry, self.root)
            if stream_sha256(self.root / entry["path"]) != entry["sha256"]:
                raise ValueError(f"feature cache shard checksum mismatch: {entry['path']}")
            self._entries.append(entry)
            self._record_ids.update(str(sample_id) for sample_id in entry["sample_ids"])
        self._feature_dim = int(document["feature_dim"]) if document.get("feature_dim") is not None else None
        self._complete = bool(document.get("complete"))

    def _normalise_record(self, record: dict[str, Any]) -> dict[str, Any]:
        first = torch.as_tensor(record["t1"]).detach().to(device="cpu", dtype=torch.float16).contiguous()
        second = torch.as_tensor(record["t2"]).detach().to(device="cpu", dtype=torch.float16).contiguous()
        if first.ndim != 2 or second.ndim != 2 or first.shape != second.shape:
            raise ValueError("paired cached visual tokens must share a two-dimensional shape")
        feature_dim = int(first.shape[-1])
        if self._feature_dim is None:
            self._feature_dim = feature_dim
        elif self._feature_dim != feature_dim:
            raise ValueError("feature cache records must share one feature dimension")
        return {"t1": first, "t2": second, "grid_size": [int(value) for value in record["grid_size"]]}

    def _write_index(self) -> None:
        _atomic_json_write(self.index_path, {
            "format_version": FORMAT_VERSION,
            "manifest_sha256": self.manifest_sha256,
            "base_model_id": self.base_model_id,
            "shard_size": self.shard_size,
            "feature_dim": self._feature_dim,
            "record_count": len(self._record_ids),
            "complete": self._complete,
            "shards": self._entries,
        })


class FeatureCacheStore:
    """Read one verified feature shard at a time during evidence training."""

    def __init__(self, root: Path, document: dict[str, Any]) -> None:
        self.root = Path(root)
        self.document = document
        self._entries_by_sample: dict[str, dict[str, Any]] = {}
        for entry in document["shards"]:
            _validate_entry(entry, self.root)
            for sample_id in entry["sample_ids"]:
                if sample_id in self._entries_by_sample:
                    raise ValueError(f"duplicate sample id in feature cache: {sample_id}")
                self._entries_by_sample[str(sample_id)] = entry
        if int(document.get("record_count", -1)) != len(self._entries_by_sample):
            raise ValueError("feature cache index record count mismatch")
        self._active_entry: dict[str, Any] | None = None
        self._active_records: dict[str, dict[str, Any]] = {}
        self._validated_shards: set[str] = set()

    @classmethod
    def open(cls, root: Path) -> "FeatureCacheStore":
        root = Path(root)
        if root.is_file():
            raise ValueError("legacy monolithic feature cache v1 is not supported; rebuild the R0.5 cache")
        document = _read_index(root / INDEX_NAME)
        if document.get("format_version") != FORMAT_VERSION:
            raise ValueError("legacy feature cache v1 is not supported; rebuild the R0.5 cache")
        if not document.get("complete"):
            raise ValueError("feature cache is incomplete; resume R0.5 before evidence training")
        return cls(root, document)

    @property
    def record_ids(self) -> set[str]:
        return set(self._entries_by_sample)

    @property
    def loaded_shard_count(self) -> int:
        return int(self._active_entry is not None)

    @property
    def base_model_id(self) -> str:
        return str(self.document["base_model_id"])

    @property
    def manifest_sha256(self) -> str:
        return str(self.document["manifest_sha256"])

    @property
    def feature_dim(self) -> int:
        return int(self.document["feature_dim"])

    @property
    def identity_sha256(self) -> str:
        return stream_sha256(self.root / INDEX_NAME)

    def get(self, sample_id: str) -> dict[str, Any]:
        entry = self._entries_by_sample.get(sample_id)
        if entry is None:
            raise KeyError(sample_id)
        if self._active_entry is not entry:
            self._load_entry(entry)
        try:
            return self._active_records[sample_id]
        except KeyError as error:
            raise ValueError(f"feature cache shard omitted declared sample: {sample_id}") from error

    def _load_entry(self, entry: dict[str, Any]) -> None:
        shard_path = self.root / entry["path"]
        if entry["path"] not in self._validated_shards:
            if stream_sha256(shard_path) != entry["sha256"]:
                raise ValueError(f"feature cache shard checksum mismatch: {entry['path']}")
            self._validated_shards.add(entry["path"])
        payload = torch.load(shard_path, map_location="cpu", weights_only=False)
        records = payload.get("records") if isinstance(payload, dict) else None
        if not isinstance(records, dict):
            raise ValueError(f"feature cache shard is malformed: {entry['path']}")
        self._active_entry = entry
        self._active_records = records


def _read_index(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError("feature cache index is missing; rebuild the R0.5 cache")
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("feature cache index must be a JSON object")
    return document


def _validate_entry(entry: Any, root: Path) -> None:
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not isinstance(entry.get("sha256"), str):
        raise ValueError("feature cache index contains an invalid shard entry")
    relative = Path(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("feature cache shard path must stay inside the cache root")
    if not isinstance(entry.get("sample_ids"), list) or not entry["sample_ids"]:
        raise ValueError("feature cache shard must declare at least one sample id")
    if not (root / relative).is_file():
        raise ValueError(f"feature cache shard is missing: {entry['path']}")
