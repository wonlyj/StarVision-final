"""Task and event models shared by backend adapters."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Tuple


class TaskState(str, Enum):
    """Persisted lifecycle states for one Web task."""

    ACCEPTED = "accepted"
    VALIDATING = "validating"
    QUEUED = "queued"
    RUNNING = "running"
    CANCEL_REQUESTED = "cancel_requested"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    INTERRUPTED = "interrupted"


TERMINAL_TASK_STATES = frozenset({
    TaskState.COMPLETED,
    TaskState.PARTIAL,
    TaskState.FAILED,
    TaskState.CANCELLED,
    TaskState.REJECTED,
    TaskState.INTERRUPTED,
})


@dataclass(frozen=True)
class TaskSnapshot:
    """Current authoritative state of a submitted task."""

    task_id: str
    session_id: str
    conversation_id: str
    content: str
    asset_roles: Tuple[Tuple[str, str], ...]
    client_request_id: str
    state: TaskState
    stage: str
    cancel_requested: bool
    created_at: str
    updated_at: str
    result: Optional[Dict[str, Any]] = None
    source: str = "conversation"
    requested_module: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    retry_of_task_id: Optional[str] = None
    retry_mode: str = "full"


@dataclass(frozen=True)
class TaskEvent:
    """One immutable event in a task's ordered stream."""

    event_id: int
    task_id: str
    type: str
    timestamp: str
    data: Dict[str, Any]


@dataclass(frozen=True)
class SessionSnapshot:
    """Server-side browser session metadata."""

    session_id: str
    locale: str
    created_at: str
    expires_at: str
    revoked_at: Optional[str] = None


@dataclass(frozen=True)
class ConversationSnapshot:
    """One session-owned conversation."""

    conversation_id: str
    session_id: str
    title: str
    created_at: str
    updated_at: str
    deleted_at: Optional[str] = None


@dataclass(frozen=True)
class MessageSnapshot:
    """One persisted user or assistant conversation message."""

    message_id: str
    conversation_id: str
    role: str
    content: str
    asset_roles: Tuple[Tuple[str, str], ...]
    task_id: Optional[str]
    created_at: str


@dataclass(frozen=True)
class AssetSnapshot:
    """Metadata for one validated, session-owned image asset."""

    asset_id: str
    session_id: str
    status: str
    original_filename: str
    storage_key: str
    media_type: str
    size_bytes: int
    sha256: str
    width: int
    height: int
    bands: int
    created_at: str
    expires_at: Optional[str] = None
    deleted_at: Optional[str] = None


@dataclass(frozen=True)
class ArtifactSnapshot:
    """Metadata for one session-authorized generated file."""

    artifact_id: str
    session_id: str
    task_id: str
    step_id: Optional[str]
    kind: str
    storage_key: str
    media_type: str
    size_bytes: int
    sha256: str
    width: Optional[int]
    height: Optional[int]
    created_at: str
    expires_at: Optional[str] = None
    deleted_at: Optional[str] = None


@dataclass(frozen=True)
class TaskStepSnapshot:
    """Persisted public execution state for one plan step."""

    step_id: str
    task_id: str
    ordinal: int
    module_name: str
    label: str
    state: str
    depends_on: Tuple[str, ...]
    result: Optional[Dict[str, Any]] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None


@dataclass(frozen=True)
class WorkerHeartbeat:
    """Latest liveness and runtime summary from one Worker process."""

    worker_id: str
    status: str
    last_seen_at: str
    current_task_id: Optional[str]
    current_step_id: Optional[str]
    loaded_module: Optional[str]
    registry: Tuple[str, ...]
    version: str
    code_identity: str
    runtime_mode: str = "real"
    artifact_paths_verified: bool = True
