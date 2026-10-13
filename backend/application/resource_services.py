"""Session, conversation, and controlled image asset use cases."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import BinaryIO, List, Tuple
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

from backend.domain.errors import (
    InvalidCursor,
    PayloadTooLarge,
    SessionNotFound,
    UnsupportedMediaType,
)
from backend.domain.models import (
    AssetSnapshot,
    ArtifactSnapshot,
    ConversationSnapshot,
    MessageSnapshot,
    SessionSnapshot,
)
from backend.infrastructure.sqlite_store import SQLiteStore


SESSION_COOKIE_NAME = "starvision_session"


@dataclass(frozen=True)
class CreatedSession:
    """New session metadata plus the raw token returned only to the cookie."""

    snapshot: SessionSnapshot
    token: str


class SessionService:
    """Create and resolve opaque server-side browser sessions."""

    def __init__(self, store: SQLiteStore, lifetime_hours: int = 24) -> None:
        self.store = store
        self.lifetime_hours = lifetime_hours

    def create(self, locale: str = "zh-CN") -> CreatedSession:
        """Create an opaque-token browser session."""
        now = datetime.now(timezone.utc)
        token = secrets.token_urlsafe(32)
        snapshot = SessionSnapshot(
            session_id=f"ses_{uuid4().hex}",
            locale=locale,
            created_at=now.isoformat(),
            expires_at=(now + timedelta(hours=self.lifetime_hours)).isoformat(),
        )
        self.store.create_session(snapshot, self._hash_token(token))
        return CreatedSession(snapshot=snapshot, token=token)

    def resolve_token(self, token: str) -> SessionSnapshot:
        """Resolve a raw cookie token to an active Session."""
        return self.store.get_session_by_token_hash(
            self._hash_token(token),
            self._now(),
        )

    def ensure_development_session(self, session_id: str) -> SessionSnapshot:
        """Keep the explicit development header compatible with old clients."""
        try:
            return self.store.get_session(session_id, self._now())
        except SessionNotFound:
            now = datetime.now(timezone.utc)
            snapshot = SessionSnapshot(
                session_id=session_id,
                locale="zh-CN",
                created_at=now.isoformat(),
                expires_at=(now + timedelta(hours=self.lifetime_hours)).isoformat(),
            )
            return self.store.create_session(
                snapshot,
                self._hash_token(f"development:{session_id}"),
            )

    def revoke(self, session_id: str) -> None:
        """Revoke a Session and cancel its active tasks."""
        self.store.revoke_session(session_id, self._now())

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()


class ConversationService:
    """Manage session-owned conversations."""

    def __init__(self, store: SQLiteStore) -> None:
        self.store = store

    def create(self, session_id: str, title: str) -> ConversationSnapshot:
        """Create one conversation owned by a Session."""
        timestamp = datetime.now(timezone.utc).isoformat()
        snapshot = ConversationSnapshot(
            conversation_id=f"cnv_{uuid4().hex}",
            session_id=session_id,
            title=title.strip() or "新会话",
            created_at=timestamp,
            updated_at=timestamp,
        )
        return self.store.create_conversation(snapshot)

    def get_or_create_for_request(
        self,
        session_id: str,
        client_request_id: str,
        title: str,
    ) -> ConversationSnapshot:
        """Converge concurrent implicit calls on one stable conversation."""
        digest = hashlib.sha256(
            f"{session_id}\0{client_request_id}".encode("utf-8")
        ).hexdigest()
        timestamp = datetime.now(timezone.utc).isoformat()
        snapshot = ConversationSnapshot(
            conversation_id=f"cnv_{digest[:32]}",
            session_id=session_id,
            title=title.strip() or "新会话",
            created_at=timestamp,
            updated_at=timestamp,
        )
        return self.store.get_or_create_conversation(snapshot)

    def list(
        self,
        session_id: str,
        limit: int = 20,
        cursor: str | None = None,
    ) -> Tuple[List[ConversationSnapshot], str | None]:
        """List one cursor page of recent Session conversations."""
        offset = _decode_cursor(cursor)
        rows = self.store.list_conversations(session_id, limit + 1, offset)
        has_more = len(rows) > limit
        items = rows[:limit]
        next_cursor = _encode_cursor(offset + limit) if has_more else None
        return items, next_cursor

    def get(self, session_id: str, conversation_id: str) -> ConversationSnapshot:
        """Get a conversation after enforcing Session ownership."""
        return self.store.get_conversation(session_id, conversation_id)

    def list_messages(
        self,
        session_id: str,
        conversation_id: str,
        limit: int = 50,
        cursor: str | None = None,
    ) -> Tuple[List[MessageSnapshot], str | None]:
        """List one cursor page of messages in an owned conversation."""
        offset = _decode_cursor(cursor)
        rows = self.store.list_messages(
            session_id,
            conversation_id,
            limit + 1,
            offset,
        )
        has_more = len(rows) > limit
        items = rows[:limit]
        next_cursor = _encode_cursor(offset + limit) if has_more else None
        return items, next_cursor

    def delete(self, session_id: str, conversation_id: str) -> None:
        """Soft-delete an owned conversation."""
        self.store.delete_conversation(
            session_id,
            conversation_id,
            datetime.now(timezone.utc).isoformat(),
        )


class AssetService:
    """Stream, validate, and persist image assets below one controlled root."""

    _FORMAT_MEDIA = {
        "PNG": ("image/png", ".png"),
        "JPEG": ("image/jpeg", ".jpg"),
        "TIFF": ("image/tiff", ".tif"),
    }

    def __init__(
        self,
        store: SQLiteStore,
        storage_root: Path,
        max_upload_bytes: int = 50 * 1024 * 1024,
        max_image_pixels: int = 64 * 1024 * 1024,
    ):
        self.store = store
        self.storage_root = Path(storage_root).resolve()
        self.assets_root = self.storage_root / "assets"
        self.previews_root = self.storage_root / "previews"
        self.temp_root = self.storage_root / "tmp"
        self.max_upload_bytes = max_upload_bytes
        self.max_image_pixels = max_image_pixels
        for directory in (
            self.assets_root,
            self.previews_root,
            self.temp_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def create(
        self,
        session_id: str,
        original_filename: str,
        declared_media_type: str,
        stream: BinaryIO,
    ) -> AssetSnapshot:
        """Stream, decode, preview, and persist one validated image."""
        asset_id = f"ast_{uuid4().hex}"
        safe_name = self._safe_filename(original_filename)
        temp_path = self._safe_path(self.temp_root, f"{asset_id}.part")
        digest = hashlib.sha256()
        size_bytes = 0
        try:
            with temp_path.open("xb") as target:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    size_bytes += len(chunk)
                    if size_bytes > self.max_upload_bytes:
                        raise PayloadTooLarge(safe_name)
                    digest.update(chunk)
                    target.write(chunk)

            media_type, extension, width, height, bands = self._inspect_image(
                temp_path,
                declared_media_type,
            )
            storage_key = f"{asset_id[4:6]}/{asset_id[6:8]}/{asset_id}{extension}"
            final_path = self._safe_path(self.assets_root, storage_key)
            final_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temp_path, final_path)
            preview_path = self._preview_path(asset_id)
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            preview_temp = self._safe_path(
                self.temp_root,
                f"{asset_id}.preview.part",
            )
            try:
                with Image.open(final_path) as image:
                    preview = image.convert("RGB")
                    preview.thumbnail((1024, 1024))
                    preview.save(preview_temp, format="JPEG", quality=85)
                os.replace(preview_temp, preview_path)
            finally:
                preview_temp.unlink(missing_ok=True)

            timestamp = datetime.now(timezone.utc).isoformat()
            snapshot = AssetSnapshot(
                asset_id=asset_id,
                session_id=session_id,
                status="ready",
                original_filename=safe_name,
                storage_key=storage_key,
                media_type=media_type,
                size_bytes=size_bytes,
                sha256=digest.hexdigest(),
                width=width,
                height=height,
                bands=bands,
                created_at=timestamp,
            )
            try:
                self.store.create_asset(snapshot)
            except Exception:
                final_path.unlink(missing_ok=True)
                preview_path.unlink(missing_ok=True)
                raise
            return snapshot
        finally:
            temp_path.unlink(missing_ok=True)

    def get(self, session_id: str, asset_id: str) -> AssetSnapshot:
        """Get an image asset after enforcing Session ownership."""
        return self.store.get_asset(session_id, asset_id)

    def delete(self, session_id: str, asset_id: str) -> None:
        """Soft-delete an image not referenced by active tasks."""
        self.store.delete_asset(
            session_id,
            asset_id,
            datetime.now(timezone.utc).isoformat(),
        )

    def resolve_path(self, session_id: str, asset_id: str) -> Path:
        """Resolve an owned asset ID to its controlled internal path."""
        asset = self.get(session_id, asset_id)
        path = self._safe_path(self.assets_root, asset.storage_key)
        if not path.is_file():
            raise UnsupportedMediaType("Asset content is unavailable")
        return path

    def resolve_preview(self, session_id: str, asset_id: str) -> Path:
        """Return the generated browser-safe JPEG preview path."""
        self.get(session_id, asset_id)
        path = self._preview_path(asset_id)
        if not path.is_file():
            raise UnsupportedMediaType("Asset preview is unavailable")
        return path

    def _preview_path(self, asset_id: str) -> Path:
        relative = f"{asset_id[4:6]}/{asset_id[6:8]}/{asset_id}.jpg"
        return self._safe_path(self.previews_root, relative)

    def _inspect_image(
        self,
        path: Path,
        declared_media_type: str,
    ) -> Tuple[str, str, int, int, int]:
        previous_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = self.max_image_pixels
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image_format = str(image.format or "").upper()
                if image_format not in self._FORMAT_MEDIA:
                    raise UnsupportedMediaType(image_format)
                media_type, extension = self._FORMAT_MEDIA[image_format]
                if declared_media_type and declared_media_type != media_type:
                    raise UnsupportedMediaType(declared_media_type)
                width, height = image.size
                if width <= 0 or height <= 0:
                    raise UnsupportedMediaType("invalid dimensions")
                if width * height > self.max_image_pixels:
                    raise PayloadTooLarge("image pixels")
                bands = len(image.getbands())
        except PayloadTooLarge:
            raise
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
            raise UnsupportedMediaType(str(error)) from error
        finally:
            Image.MAX_IMAGE_PIXELS = previous_limit
        return media_type, extension, width, height, bands

    @staticmethod
    def _safe_filename(filename: str) -> str:
        normalized = (filename or "upload").replace("\\", "/")
        safe = normalized.rsplit("/", 1)[-1].strip()
        return safe[:255] or "upload"

    @staticmethod
    def _safe_path(root: Path, relative: str) -> Path:
        root = root.resolve()
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise UnsupportedMediaType("unsafe storage path") from error
        return candidate


class ArtifactService:
    """Persist generated binary results outside task JSON and SSE payloads."""

    def __init__(
        self,
        store: SQLiteStore,
        storage_root: Path,
        max_artifact_bytes: int = 50 * 1024 * 1024,
    ):
        self.store = store
        self.storage_root = Path(storage_root).resolve()
        self.artifacts_root = self.storage_root / "artifacts"
        self.temp_root = self.storage_root / "tmp"
        self.max_artifact_bytes = max_artifact_bytes
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.temp_root.mkdir(parents=True, exist_ok=True)

    def create_png_base64(
        self,
        session_id: str,
        task_id: str,
        step_id: str | None,
        kind: str,
        encoded: str,
    ) -> ArtifactSnapshot:
        """Decode, validate, atomically store, and register one PNG artifact."""
        self.store.get_task(session_id, task_id)
        try:
            payload = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as error:
            raise UnsupportedMediaType("invalid base64 artifact") from error
        if len(payload) > self.max_artifact_bytes:
            raise PayloadTooLarge("artifact")
        try:
            with Image.open(io.BytesIO(payload)) as image:
                image.verify()
            with Image.open(io.BytesIO(payload)) as image:
                if str(image.format).upper() != "PNG":
                    raise UnsupportedMediaType("artifact must be PNG")
                width, height = image.size
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
            raise UnsupportedMediaType("invalid PNG artifact") from error

        artifact_id = f"art_{uuid4().hex}"
        storage_key = (
            f"{artifact_id[4:6]}/{artifact_id[6:8]}/{artifact_id}.png"
        )
        final_path = AssetService._safe_path(self.artifacts_root, storage_key)
        temp_path = AssetService._safe_path(
            self.temp_root,
            f"{artifact_id}.part",
        )
        final_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with temp_path.open("xb") as target:
                target.write(payload)
            os.replace(temp_path, final_path)
            snapshot = ArtifactSnapshot(
                artifact_id=artifact_id,
                session_id=session_id,
                task_id=task_id,
                step_id=step_id,
                kind=kind,
                storage_key=storage_key,
                media_type="image/png",
                size_bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
                width=width,
                height=height,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            try:
                return self.store.create_artifact(snapshot)
            except Exception:
                final_path.unlink(missing_ok=True)
                raise
        finally:
            temp_path.unlink(missing_ok=True)

    def get(self, session_id: str, artifact_id: str) -> ArtifactSnapshot:
        """Get generated artifact metadata after ownership validation."""
        return self.store.get_artifact(session_id, artifact_id)

    def resolve_path(self, session_id: str, artifact_id: str) -> Path:
        """Resolve an owned artifact ID to its controlled internal path."""
        artifact = self.get(session_id, artifact_id)
        path = AssetService._safe_path(
            self.artifacts_root,
            artifact.storage_key,
        )
        if not path.is_file():
            raise UnsupportedMediaType("Artifact content is unavailable")
        return path


def _encode_cursor(offset: int) -> str:
    payload = json.dumps({"offset": offset}, separators=(",", ":"))
    return base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")


def _decode_cursor(cursor: str | None) -> int:
    if cursor is None:
        return 0
    try:
        padding = "=" * (-len(cursor) % 4)
        payload = base64.urlsafe_b64decode(cursor + padding)
        value = json.loads(payload.decode("utf-8"))["offset"]
        if not isinstance(value, int) or value < 0:
            raise ValueError("invalid offset")
        return value
    except (
        ValueError,
        TypeError,
        KeyError,
        UnicodeError,
        binascii.Error,
    ) as error:
        raise InvalidCursor(cursor) from error
