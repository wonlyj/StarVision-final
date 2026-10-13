"""Validated environment-backed configuration for the Web backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Tuple


@dataclass(frozen=True)
class BackendSettings:
    """Control-plane settings safe to load before CUDA initialization."""

    data_root: Path
    max_upload_bytes: int = 50 * 1024 * 1024
    max_image_pixels: int = 64 * 1024 * 1024
    max_pending_tasks: int = 64
    max_pending_tasks_per_session: int = 4
    max_submissions_per_minute: int = 30
    min_free_storage_bytes: int = 512 * 1024 * 1024
    worker_freshness_seconds: int = 15
    task_timeout_seconds: int = 900
    session_lifetime_hours: int = 24
    cookie_secure: bool = False
    allow_development_session_header: bool = False
    allowed_origins: Tuple[str, ...] = ()
    allowed_hosts: Tuple[str, ...] = ("127.0.0.1", "localhost", "testserver")

    @property
    def database_path(self) -> Path:
        """Return the SQLite database below the controlled data root."""
        return self.data_root / "db" / "starvision.sqlite3"

    @property
    def storage_root(self) -> Path:
        """Return the controlled binary storage root."""
        return self.data_root / "storage"

    @classmethod
    def from_environment(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> "BackendSettings":
        """Load strict settings without importing the StarVision runtime."""
        values = os.environ if environ is None else environ
        configured = values.get("STARVISION_BACKEND_DATA_ROOT")
        data_root = (
            Path(configured)
            if configured
            else Path(__file__).resolve().parent / "runtime-data"
        )
        origins = tuple(
            item.strip().rstrip("/")
            for item in values.get(
                "STARVISION_BACKEND_ALLOWED_ORIGINS",
                "",
            ).split(",")
            if item.strip()
        )
        hosts = tuple(
            item.strip()
            for item in values.get(
                "STARVISION_BACKEND_ALLOWED_HOSTS",
                "127.0.0.1,localhost",
            ).split(",")
            if item.strip()
        )
        return cls(
            data_root=data_root.expanduser().resolve(),
            max_upload_bytes=_positive_int(
                values,
                "STARVISION_BACKEND_MAX_UPLOAD_BYTES",
                50 * 1024 * 1024,
            ),
            max_image_pixels=_positive_int(
                values,
                "STARVISION_BACKEND_MAX_IMAGE_PIXELS",
                64 * 1024 * 1024,
            ),
            max_pending_tasks=_positive_int(
                values,
                "STARVISION_BACKEND_MAX_PENDING_TASKS",
                64,
            ),
            max_pending_tasks_per_session=_positive_int(
                values,
                "STARVISION_BACKEND_MAX_PENDING_TASKS_PER_SESSION",
                4,
            ),
            max_submissions_per_minute=_positive_int(
                values,
                "STARVISION_BACKEND_MAX_SUBMISSIONS_PER_MINUTE",
                30,
            ),
            min_free_storage_bytes=_positive_int(
                values,
                "STARVISION_BACKEND_MIN_FREE_STORAGE_BYTES",
                512 * 1024 * 1024,
            ),
            worker_freshness_seconds=_positive_int(
                values,
                "STARVISION_BACKEND_WORKER_FRESHNESS_SECONDS",
                15,
            ),
            task_timeout_seconds=_positive_int(
                values,
                "STARVISION_BACKEND_TASK_TIMEOUT_SECONDS",
                900,
            ),
            session_lifetime_hours=_positive_int(
                values,
                "STARVISION_BACKEND_SESSION_HOURS",
                24,
            ),
            cookie_secure=_boolean(
                values.get("STARVISION_BACKEND_COOKIE_SECURE", "false")
            ),
            allow_development_session_header=_boolean(
                values.get(
                    "STARVISION_BACKEND_ALLOW_DEVELOPMENT_SESSION_HEADER",
                    "false",
                )
            ),
            allowed_origins=origins,
            allowed_hosts=hosts,
        )


def _positive_int(
    values: Mapping[str, str],
    name: str,
    default: int,
) -> int:
    raw = values.get(name)
    if raw is None:
        return default
    try:
        parsed = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    if parsed <= 0:
        raise ValueError(f"{name} must be positive")
    return parsed


def _boolean(raw: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError("Boolean setting must be true or false")
