"""SQLite persistence for tasks and their ordered events."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from backend.domain.errors import (
    AssetNotFound,
    ArtifactNotFound,
    AssetInUse,
    ConversationNotFound,
    IdempotencyConflict,
    QueueFull,
    RateLimited,
    SessionNotFound,
    TaskNotFound,
)
from backend.domain.models import (
    AssetSnapshot,
    ArtifactSnapshot,
    ConversationSnapshot,
    MessageSnapshot,
    SessionSnapshot,
    TERMINAL_TASK_STATES,
    TaskEvent,
    TaskSnapshot,
    TaskState,
    TaskStepSnapshot,
    WorkerHeartbeat,
)


class SQLiteStore:
    """Persist task snapshots and events with short transactions."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(
            self.database_path,
            timeout=5.0,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row

    def initialize(self) -> None:
        """Create the initial schema and configure local concurrency."""
        with self._lock, self._connection:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.execute("PRAGMA busy_timeout=5000")
            self._connection.executescript("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    token_hash TEXT NOT NULL UNIQUE,
                    locale TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    revoked_at TEXT
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    deleted_at TEXT,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
                );
                CREATE INDEX IF NOT EXISTS idx_conversations_session_updated
                    ON conversations(session_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS assets (
                    asset_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    storage_key TEXT NOT NULL UNIQUE,
                    media_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    bands INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    deleted_at TEXT,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
                );
                CREATE INDEX IF NOT EXISTS idx_assets_session_created
                    ON assets(session_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    assets_json TEXT NOT NULL DEFAULT '[]',
                    task_id TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id)
                );
                CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
                    ON messages(conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    asset_roles_json TEXT NOT NULL,
                    client_request_id TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    state TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    result_json TEXT,
                    source TEXT NOT NULL DEFAULT 'conversation',
                    requested_module TEXT,
                    parameters_json TEXT NOT NULL DEFAULT '{}',
                    retry_of_task_id TEXT,
                    retry_mode TEXT NOT NULL DEFAULT 'full',
                    priority INTEGER NOT NULL DEFAULT 0,
                    queue_seq INTEGER,
                    lease_owner TEXT,
                    lease_expires_at TEXT,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT,
                    finished_at TEXT,
                    UNIQUE(session_id, client_request_id)
                );

                CREATE INDEX IF NOT EXISTS idx_tasks_state_created
                    ON tasks(state, created_at);
                CREATE INDEX IF NOT EXISTS idx_tasks_conversation_created
                    ON tasks(conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS task_events (
                    task_id TEXT NOT NULL,
                    event_id INTEGER NOT NULL,
                    session_id TEXT NOT NULL,
                    type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    PRIMARY KEY(task_id, event_id),
                    FOREIGN KEY(task_id) REFERENCES tasks(task_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS task_steps (
                    step_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    module_name TEXT NOT NULL,
                    label TEXT NOT NULL,
                    state TEXT NOT NULL,
                    depends_on_json TEXT NOT NULL DEFAULT '[]',
                    result_json TEXT,
                    error_code TEXT,
                    error_message TEXT,
                    started_at TEXT,
                    finished_at TEXT,
                    PRIMARY KEY(task_id, step_id),
                    FOREIGN KEY(task_id) REFERENCES tasks(task_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_task_steps_task_ordinal
                    ON task_steps(task_id, ordinal);

                CREATE TABLE IF NOT EXISTS task_attempts (
                    attempt_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    attempt_no INTEGER NOT NULL,
                    worker_id TEXT NOT NULL,
                    lease_started_at TEXT NOT NULL,
                    lease_expires_at TEXT NOT NULL,
                    ended_at TEXT,
                    outcome TEXT,
                    diagnostics_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY(task_id) REFERENCES tasks(task_id) ON DELETE CASCADE,
                    UNIQUE(task_id, attempt_no)
                );

                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    step_id TEXT,
                    kind TEXT NOT NULL,
                    storage_key TEXT NOT NULL UNIQUE,
                    media_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    width INTEGER,
                    height INTEGER,
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    deleted_at TEXT,
                    FOREIGN KEY(task_id) REFERENCES tasks(task_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_artifacts_task_created
                    ON artifacts(task_id, created_at);

                CREATE TABLE IF NOT EXISTS worker_heartbeats (
                    worker_id TEXT PRIMARY KEY,
                    process_started_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_task_id TEXT,
                    current_step_id TEXT,
                    loaded_module TEXT,
                    registry_json TEXT NOT NULL DEFAULT '[]',
                    version TEXT NOT NULL,
                    code_identity TEXT NOT NULL,
                    runtime_mode TEXT NOT NULL DEFAULT 'real',
                    artifact_paths_verified INTEGER NOT NULL DEFAULT 0
                );
            """)
            self._connection.execute(
                """
                INSERT OR IGNORE INTO schema_migrations(version, name, applied_at)
                VALUES (1, 'backend_foundation', CURRENT_TIMESTAMP)
                """
            )
            self._ensure_task_columns()
            self._ensure_heartbeat_columns()
            migrated_steps = self._ensure_task_step_identity()
            self._ensure_task_step_backfill(force=migrated_steps)

    def close(self) -> None:
        """Close the process-local database connection."""
        with self._lock:
            self._connection.close()

    def is_ready(self) -> bool:
        """Return whether the process-local connection can execute a query."""
        with self._lock:
            row = self._connection.execute("SELECT 1 AS value").fetchone()
        return row is not None and int(row["value"]) == 1

    def create_session(
        self,
        snapshot: SessionSnapshot,
        token_hash: str,
    ) -> SessionSnapshot:
        """Persist one opaque-token browser session."""
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO sessions (
                    session_id, token_hash, locale, created_at,
                    last_seen_at, expires_at, revoked_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.session_id,
                    token_hash,
                    snapshot.locale,
                    snapshot.created_at,
                    snapshot.created_at,
                    snapshot.expires_at,
                    snapshot.revoked_at,
                ),
            )
        return snapshot

    def get_session_by_token_hash(
        self,
        token_hash: str,
        now: str,
    ) -> SessionSnapshot:
        """Resolve an active browser token without storing the raw token."""
        with self._lock, self._connection:
            row = self._connection.execute(
                """
                SELECT * FROM sessions
                WHERE token_hash = ? AND revoked_at IS NULL AND expires_at > ?
                """,
                (token_hash, now),
            ).fetchone()
            if row is None:
                raise SessionNotFound(token_hash)
            self._connection.execute(
                "UPDATE sessions SET last_seen_at = ? WHERE session_id = ?",
                (now, row["session_id"]),
            )
        return self._session(row)

    def get_session(self, session_id: str, now: str) -> SessionSnapshot:
        """Return an active session by its internal identity."""
        with self._lock:
            row = self._connection.execute(
                """
                SELECT * FROM sessions
                WHERE session_id = ? AND revoked_at IS NULL AND expires_at > ?
                """,
                (session_id, now),
            ).fetchone()
        if row is None:
            raise SessionNotFound(session_id)
        return self._session(row)

    def revoke_session(self, session_id: str, timestamp: str) -> None:
        """Atomically revoke a session and cancel its non-terminal tasks."""
        with self._lock, self._connection:
            rows = self._connection.execute(
                "SELECT * FROM tasks WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            for row in rows:
                current_state = TaskState(row["state"])
                if (
                    current_state in TERMINAL_TASK_STATES
                    or current_state is TaskState.CANCEL_REQUESTED
                ):
                    continue
                if current_state is TaskState.RUNNING:
                    next_state = TaskState.CANCEL_REQUESTED
                    next_stage = str(row["stage"])
                    event_type = "cancellation_requested"
                else:
                    next_state = TaskState.CANCELLED
                    next_stage = "cancelled"
                    event_type = "task_cancelled"
                self._connection.execute(
                    """
                    UPDATE tasks
                    SET state = ?, stage = ?, cancel_requested = 1,
                        updated_at = ?
                    WHERE task_id = ? AND state = ?
                    """,
                    (
                        next_state.value,
                        next_stage,
                        timestamp,
                        row["task_id"],
                        current_state.value,
                    ),
                )
                self._insert_event(session_id, TaskEvent(
                    event_id=self._next_event_id(str(row["task_id"])),
                    task_id=str(row["task_id"]),
                    type=event_type,
                    timestamp=timestamp,
                    data={
                        "state": next_state.value,
                        "stage": next_stage,
                        "reason": "session_revoked",
                    },
                ))
            updated = self._connection.execute(
                """
                UPDATE sessions SET revoked_at = ?
                WHERE session_id = ? AND revoked_at IS NULL
                """,
                (timestamp, session_id),
            )
        if updated.rowcount == 0:
            raise SessionNotFound(session_id)

    def create_conversation(
        self,
        snapshot: ConversationSnapshot,
    ) -> ConversationSnapshot:
        """Persist one session-owned conversation."""
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO conversations (
                    conversation_id, session_id, title, created_at,
                    updated_at, deleted_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.conversation_id,
                    snapshot.session_id,
                    snapshot.title,
                    snapshot.created_at,
                    snapshot.updated_at,
                    snapshot.deleted_at,
                ),
            )
        return snapshot

    def get_or_create_conversation(
        self,
        snapshot: ConversationSnapshot,
    ) -> ConversationSnapshot:
        """Atomically create or return one deterministic conversation."""
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT OR IGNORE INTO conversations (
                    conversation_id, session_id, title, created_at,
                    updated_at, deleted_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.conversation_id,
                    snapshot.session_id,
                    snapshot.title,
                    snapshot.created_at,
                    snapshot.updated_at,
                    snapshot.deleted_at,
                ),
            )
            row = self._connection.execute(
                """
                SELECT * FROM conversations
                WHERE conversation_id = ? AND session_id = ?
                  AND deleted_at IS NULL
                """,
                (snapshot.conversation_id, snapshot.session_id),
            ).fetchone()
        if row is None:
            raise ConversationNotFound(snapshot.conversation_id)
        return self._conversation(row)

    def get_conversation(
        self,
        session_id: str,
        conversation_id: str,
    ) -> ConversationSnapshot:
        """Get a non-deleted conversation while enforcing ownership."""
        with self._lock:
            row = self._connection.execute(
                """
                SELECT * FROM conversations
                WHERE conversation_id = ? AND session_id = ?
                  AND deleted_at IS NULL
                """,
                (conversation_id, session_id),
            ).fetchone()
        if row is None:
            raise ConversationNotFound(conversation_id)
        return self._conversation(row)

    def list_conversations(
        self,
        session_id: str,
        limit: int = 20,
        offset: int = 0,
    ) -> List[ConversationSnapshot]:
        """List recent non-deleted conversations for one session."""
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM conversations
                WHERE session_id = ? AND deleted_at IS NULL
                ORDER BY updated_at DESC, conversation_id DESC
                LIMIT ? OFFSET ?
                """,
                (session_id, limit, offset),
            ).fetchall()
        return [self._conversation(row) for row in rows]

    def delete_conversation(
        self,
        session_id: str,
        conversation_id: str,
        timestamp: str,
    ) -> None:
        """Soft-delete a conversation while preserving task audit records."""
        with self._lock, self._connection:
            updated = self._connection.execute(
                """
                UPDATE conversations SET deleted_at = ?, updated_at = ?
                WHERE conversation_id = ? AND session_id = ?
                  AND deleted_at IS NULL
                """,
                (timestamp, timestamp, conversation_id, session_id),
            )
        if updated.rowcount != 1:
            raise ConversationNotFound(conversation_id)

    def create_asset(self, snapshot: AssetSnapshot) -> AssetSnapshot:
        """Persist metadata only after the validated file is durable."""
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO assets (
                    asset_id, session_id, status, original_filename,
                    storage_key, media_type, size_bytes, sha256, width,
                    height, bands, created_at, expires_at, deleted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.asset_id,
                    snapshot.session_id,
                    snapshot.status,
                    snapshot.original_filename,
                    snapshot.storage_key,
                    snapshot.media_type,
                    snapshot.size_bytes,
                    snapshot.sha256,
                    snapshot.width,
                    snapshot.height,
                    snapshot.bands,
                    snapshot.created_at,
                    snapshot.expires_at,
                    snapshot.deleted_at,
                ),
            )
        return snapshot

    def get_asset(self, session_id: str, asset_id: str) -> AssetSnapshot:
        """Get one ready asset while enforcing session ownership."""
        with self._lock:
            row = self._connection.execute(
                """
                SELECT * FROM assets
                WHERE asset_id = ? AND session_id = ?
                  AND status = 'ready' AND deleted_at IS NULL
                """,
                (asset_id, session_id),
            ).fetchone()
        if row is None:
            raise AssetNotFound(asset_id)
        return self._asset(row)

    def get_asset_original_filenames(
        self,
        session_id: str,
        asset_ids: Tuple[str, ...],
    ) -> Dict[str, str]:
        """Return server-owned filenames for referenced assets in one Session."""
        unique_ids = tuple(dict.fromkeys(asset_ids))
        if not unique_ids:
            return {}
        placeholders = ",".join("?" for _ in unique_ids)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT asset_id, original_filename FROM assets
                WHERE session_id = ? AND asset_id IN ({placeholders})
                """,
                (session_id, *unique_ids),
            ).fetchall()
        return {
            str(row["asset_id"]): str(row["original_filename"])
            for row in rows
        }

    def assert_assets_owned(
        self,
        session_id: str,
        asset_ids: Tuple[str, ...],
    ) -> None:
        """Reject a task unless every referenced asset is ready and owned."""
        for asset_id in asset_ids:
            self.get_asset(session_id, asset_id)

    def delete_asset(
        self,
        session_id: str,
        asset_id: str,
        timestamp: str,
    ) -> None:
        """Soft-delete an unreferenced asset for later physical cleanup."""
        self.get_asset(session_id, asset_id)
        active_states = tuple(state.value for state in (
            TaskState.ACCEPTED,
            TaskState.VALIDATING,
            TaskState.QUEUED,
            TaskState.RUNNING,
            TaskState.CANCEL_REQUESTED,
        ))
        placeholders = ",".join("?" for _ in active_states)
        with self._lock, self._connection:
            rows = self._connection.execute(
                f"SELECT asset_roles_json FROM tasks WHERE session_id = ? "
                f"AND state IN ({placeholders})",
                (session_id, *active_states),
            ).fetchall()
            if any(
                asset_id in {item[0] for item in json.loads(row["asset_roles_json"])}
                for row in rows
            ):
                raise AssetInUse(asset_id)
            self._connection.execute(
                """
                UPDATE assets SET deleted_at = ?, status = 'deleted'
                WHERE asset_id = ? AND session_id = ?
                """,
                (timestamp, asset_id, session_id),
            )

    def find_by_idempotency_key(
        self,
        session_id: str,
        client_request_id: str,
    ) -> Optional[Tuple[TaskSnapshot, str]]:
        """Return the existing task and request hash for a client key."""
        with self._lock:
            row = self._connection.execute(
                """
                SELECT * FROM tasks
                WHERE session_id = ? AND client_request_id = ?
                """,
                (session_id, client_request_id),
            ).fetchone()
        if row is None:
            return None
        return self._snapshot(row), str(row["request_hash"])

    def count_pending_tasks(self, session_id: Optional[str] = None) -> int:
        """Return the bounded queue pressure including active work."""
        states = (
            TaskState.ACCEPTED.value,
            TaskState.VALIDATING.value,
            TaskState.QUEUED.value,
            TaskState.RUNNING.value,
            TaskState.CANCEL_REQUESTED.value,
        )
        placeholders = ",".join("?" for _ in states)
        with self._lock:
            query = (
                f"SELECT COUNT(*) AS value FROM tasks "
                f"WHERE state IN ({placeholders})"
            )
            parameters: Tuple[Any, ...] = states
            if session_id is not None:
                query += " AND session_id = ?"
                parameters = (*states, session_id)
            row = self._connection.execute(query, parameters).fetchone()
        return int(row["value"])

    def count_tasks_since(self, session_id: str, timestamp: str) -> int:
        """Count newly submitted tasks in one Session after a timestamp."""
        with self._lock:
            row = self._connection.execute(
                """
                SELECT COUNT(*) AS value FROM tasks
                WHERE session_id = ? AND created_at >= ?
                """,
                (session_id, timestamp),
            ).fetchone()
        return int(row["value"])

    def create_task(
        self,
        snapshot: TaskSnapshot,
        request_hash: str,
        received_event: TaskEvent,
        user_message: Optional[MessageSnapshot] = None,
        max_pending_tasks: int = 64,
        max_pending_tasks_per_session: int = 4,
        recent_since: Optional[str] = None,
        max_recent_tasks: int = 30,
    ) -> TaskSnapshot:
        """Atomically enforce quotas and create a task with its first event."""
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            existing = self._connection.execute(
                """
                SELECT * FROM tasks
                WHERE session_id = ? AND client_request_id = ?
                """,
                (snapshot.session_id, snapshot.client_request_id),
            ).fetchone()
            if existing is not None:
                if str(existing["request_hash"]) != request_hash:
                    raise IdempotencyConflict(snapshot.client_request_id)
                return self._snapshot(existing)
            states = tuple(state.value for state in (
                TaskState.ACCEPTED,
                TaskState.VALIDATING,
                TaskState.QUEUED,
                TaskState.RUNNING,
                TaskState.CANCEL_REQUESTED,
            ))
            placeholders = ",".join("?" for _ in states)
            global_count = self._connection.execute(
                f"SELECT COUNT(*) AS value FROM tasks "
                f"WHERE state IN ({placeholders})",
                states,
            ).fetchone()
            if int(global_count["value"]) >= max_pending_tasks:
                raise QueueFull(max_pending_tasks)
            session_count = self._connection.execute(
                f"SELECT COUNT(*) AS value FROM tasks "
                f"WHERE state IN ({placeholders}) AND session_id = ?",
                (*states, snapshot.session_id),
            ).fetchone()
            if (
                int(session_count["value"])
                >= max_pending_tasks_per_session
            ):
                raise QueueFull(max_pending_tasks_per_session)
            if recent_since is not None:
                recent_count = self._connection.execute(
                    """
                    SELECT COUNT(*) AS value FROM tasks
                    WHERE session_id = ? AND created_at >= ?
                    """,
                    (snapshot.session_id, recent_since),
                ).fetchone()
                if int(recent_count["value"]) >= max_recent_tasks:
                    raise RateLimited(snapshot.session_id)
            self._connection.execute(
                """
                INSERT INTO tasks (
                    task_id, session_id, conversation_id, content,
                    asset_roles_json, client_request_id, request_hash,
                    state, stage, cancel_requested, created_at, updated_at,
                    source, requested_module, parameters_json,
                    retry_of_task_id, retry_mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.task_id,
                    snapshot.session_id,
                    snapshot.conversation_id,
                    snapshot.content,
                    json.dumps(snapshot.asset_roles, ensure_ascii=False),
                    snapshot.client_request_id,
                    request_hash,
                    snapshot.state.value,
                    snapshot.stage,
                    int(snapshot.cancel_requested),
                    snapshot.created_at,
                    snapshot.updated_at,
                    snapshot.source,
                    snapshot.requested_module,
                    json.dumps(
                        snapshot.parameters or {},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    snapshot.retry_of_task_id,
                    snapshot.retry_mode,
                ),
            )
            self._insert_event(snapshot.session_id, received_event)
            if user_message is not None:
                self._insert_message(user_message)
        return snapshot

    def list_messages(
        self,
        session_id: str,
        conversation_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> List[MessageSnapshot]:
        """List messages after enforcing conversation ownership."""
        self.get_conversation(session_id, conversation_id)
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at, message_id
                LIMIT ? OFFSET ?
                """,
                (conversation_id, limit, offset),
            ).fetchall()
        return [self._message(row) for row in rows]

    def get_task(self, session_id: str, task_id: str) -> TaskSnapshot:
        """Get one task while enforcing its session ownership."""
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ? AND session_id = ?",
                (task_id, session_id),
            ).fetchone()
        if row is None:
            raise TaskNotFound(task_id)
        return self._snapshot(row)

    def list_tasks(
        self,
        session_id: str,
        limit: int = 20,
    ) -> List[TaskSnapshot]:
        """List newest task snapshots while enforcing session ownership."""
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM tasks
                WHERE session_id = ?
                ORDER BY updated_at DESC, task_id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [self._snapshot(row) for row in rows]

    def list_events(
        self,
        session_id: str,
        task_id: str,
        after_event_id: int = 0,
    ) -> List[TaskEvent]:
        """List committed task events after one cursor."""
        self.get_task(session_id, task_id)
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT event_id, task_id, type, timestamp, data_json
                FROM task_events
                WHERE task_id = ? AND event_id > ?
                ORDER BY event_id
                """,
                (task_id, after_event_id),
            ).fetchall()
        return [self._event(row) for row in rows]

    def request_cancellation(
        self,
        session_id: str,
        task_id: str,
        timestamp: str,
    ) -> TaskSnapshot:
        """Atomically apply cancellation semantics to the current task state."""
        while True:
            with self._lock, self._connection:
                current = self._connection.execute(
                    "SELECT * FROM tasks WHERE task_id = ? AND session_id = ?",
                    (task_id, session_id),
                ).fetchone()
                if current is None:
                    raise TaskNotFound(task_id)

                current_state = TaskState(current["state"])
                if (
                    current_state in TERMINAL_TASK_STATES
                    or current_state is TaskState.CANCEL_REQUESTED
                ):
                    return self._snapshot(current)
                if current_state in {
                    TaskState.ACCEPTED,
                    TaskState.VALIDATING,
                    TaskState.QUEUED,
                }:
                    next_state = TaskState.CANCELLED
                    next_stage = "cancelled"
                    event_type = "task_cancelled"
                elif current_state is TaskState.RUNNING:
                    next_state = TaskState.CANCEL_REQUESTED
                    next_stage = str(current["stage"])
                    event_type = "cancellation_requested"
                else:
                    return self._snapshot(current)

                updated = self._connection.execute(
                    """
                    UPDATE tasks
                    SET state = ?, stage = ?, cancel_requested = 1,
                        updated_at = ?
                    WHERE task_id = ? AND session_id = ? AND state = ?
                    """,
                    (
                        next_state.value,
                        next_stage,
                        timestamp,
                        task_id,
                        session_id,
                        current_state.value,
                    ),
                )
                if updated.rowcount != 1:
                    continue
                self._insert_event(session_id, TaskEvent(
                    event_id=self._next_event_id(task_id),
                    task_id=task_id,
                    type=event_type,
                    timestamp=timestamp,
                    data={
                        "state": next_state.value,
                        "stage": next_stage,
                    },
                ))
                row = self._connection.execute(
                    "SELECT * FROM tasks WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                return self._snapshot(row)

    def queue_task(
        self,
        session_id: str,
        task_id: str,
        timestamp: str,
    ) -> TaskSnapshot:
        """Move one accepted task into the durable queue."""
        return self._transition_with_event(
            session_id=session_id,
            task_id=task_id,
            expected_states=(TaskState.ACCEPTED,),
            state=TaskState.QUEUED,
            stage="queued",
            timestamp=timestamp,
            event_type="task_queued",
        )

    def claim_next_task(
        self,
        worker_id: str,
        timestamp: str,
        lease_seconds: int = 30,
    ) -> Optional[TaskSnapshot]:
        """Atomically claim the oldest queued task for one worker."""
        with self._lock, self._connection:
            row = self._connection.execute(
                """
                SELECT * FROM tasks
                WHERE state = ?
                ORDER BY priority DESC, COALESCE(queue_seq, rowid), created_at
                LIMIT 1
                """,
                (TaskState.QUEUED.value,),
            ).fetchone()
            if row is None:
                return None
            task_id = str(row["task_id"])
            attempt_no = int(row["attempt_count"] or 0) + 1
            lease_expires_at = (
                datetime.fromisoformat(timestamp)
                + timedelta(seconds=max(lease_seconds, 5))
            ).isoformat()
            updated = self._connection.execute(
                """
                UPDATE tasks
                SET state = ?, stage = ?, updated_at = ?,
                    lease_owner = ?, lease_expires_at = ?,
                    attempt_count = ?, started_at = COALESCE(started_at, ?)
                WHERE task_id = ? AND state = ?
                """,
                (
                    TaskState.RUNNING.value,
                    "step_running",
                    timestamp,
                    worker_id,
                    lease_expires_at,
                    attempt_no,
                    timestamp,
                    task_id,
                    TaskState.QUEUED.value,
                ),
            )
            if updated.rowcount != 1:
                return None
            self._connection.execute(
                """
                INSERT INTO task_attempts (
                    attempt_id, task_id, attempt_no, worker_id,
                    lease_started_at, lease_expires_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    f"att_{uuid4().hex}",
                    task_id,
                    attempt_no,
                    worker_id,
                    timestamp,
                    lease_expires_at,
                ),
            )
            self._insert_event(str(row["session_id"]), TaskEvent(
                event_id=self._next_event_id(task_id),
                task_id=task_id,
                type="task_started",
                timestamp=timestamp,
                data={
                    "state": TaskState.RUNNING.value,
                    "stage": "step_running",
                    "worker_id": worker_id,
                    "lease_expires_at": lease_expires_at,
                },
            ))
            claimed = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return self._snapshot(claimed)

    def complete_task(
        self,
        session_id: str,
        task_id: str,
        result: Dict[str, Any],
        timestamp: str,
        terminal_state: TaskState = TaskState.COMPLETED,
    ) -> TaskSnapshot:
        """Commit the result and completion event in one transaction."""
        if terminal_state not in {TaskState.COMPLETED, TaskState.PARTIAL}:
            raise ValueError("terminal_state must be completed or partial")
        terminal_stage = terminal_state.value
        event_type = (
            "task_completed"
            if terminal_state is TaskState.COMPLETED
            else "task_partial"
        )
        with self._lock, self._connection:
            updated = self._connection.execute(
                """
                UPDATE tasks
                SET state = ?, stage = ?, updated_at = ?, result_json = ?,
                    finished_at = ?, lease_owner = NULL,
                    lease_expires_at = NULL
                WHERE task_id = ? AND session_id = ?
                  AND state = ?
                """,
                (
                    terminal_state.value,
                    terminal_stage,
                    timestamp,
                    json.dumps(result, ensure_ascii=False, sort_keys=True),
                    timestamp,
                    task_id,
                    session_id,
                    TaskState.RUNNING.value,
                ),
            )
            if updated.rowcount != 1:
                current = self._connection.execute(
                    "SELECT state FROM tasks WHERE task_id = ? AND session_id = ?",
                    (task_id, session_id),
                ).fetchone()
                if (
                    current is not None
                    and TaskState(current["state"])
                    is TaskState.CANCEL_REQUESTED
                ):
                    return self.cancel_running_task(
                        session_id,
                        task_id,
                        timestamp,
                    )
                raise TaskNotFound(task_id)
            self._connection.execute(
                """
                UPDATE task_attempts
                SET ended_at = ?, outcome = ?
                WHERE task_id = ? AND ended_at IS NULL
                """,
                (timestamp, terminal_state.value, task_id),
            )
            self._insert_event(session_id, TaskEvent(
                event_id=self._next_event_id(task_id),
                task_id=task_id,
                type=event_type,
                timestamp=timestamp,
                data={
                    "state": terminal_state.value,
                    "stage": terminal_stage,
                },
            ))
            response_text = result.get("response")
            if isinstance(response_text, str) and response_text:
                task_row = self._connection.execute(
                    "SELECT conversation_id FROM tasks WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                conversation_exists = self._connection.execute(
                    "SELECT 1 FROM conversations WHERE conversation_id = ?",
                    (task_row["conversation_id"],),
                ).fetchone()
                if conversation_exists is not None:
                    self._insert_message(MessageSnapshot(
                        message_id=f"msg_{uuid4().hex}",
                        conversation_id=str(task_row["conversation_id"]),
                        role="assistant",
                        content=response_text,
                        asset_roles=(),
                        task_id=task_id,
                        created_at=timestamp,
                    ))
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return self._snapshot(row)

    def fail_task(
        self,
        session_id: str,
        task_id: str,
        error_code: str,
        message: str,
        timestamp: str,
    ) -> TaskSnapshot:
        """Commit one sanitized execution failure and its terminal event."""
        result = {"error_code": error_code, "message": message}
        with self._lock, self._connection:
            updated = self._connection.execute(
                """
                UPDATE tasks
                SET state = ?, stage = ?, updated_at = ?, result_json = ?,
                    finished_at = ?, lease_owner = NULL,
                    lease_expires_at = NULL
                WHERE task_id = ? AND session_id = ?
                  AND state = ?
                """,
                (
                    TaskState.FAILED.value,
                    "failed",
                    timestamp,
                    json.dumps(result, ensure_ascii=False, sort_keys=True),
                    timestamp,
                    task_id,
                    session_id,
                    TaskState.RUNNING.value,
                ),
            )
            if updated.rowcount != 1:
                current = self._connection.execute(
                    "SELECT state FROM tasks WHERE task_id = ? AND session_id = ?",
                    (task_id, session_id),
                ).fetchone()
                if (
                    current is not None
                    and TaskState(current["state"])
                    is TaskState.CANCEL_REQUESTED
                ):
                    return self.cancel_running_task(
                        session_id,
                        task_id,
                        timestamp,
                    )
                raise TaskNotFound(task_id)
            self._connection.execute(
                """
                UPDATE task_attempts
                SET ended_at = ?, outcome = 'failed'
                WHERE task_id = ? AND ended_at IS NULL
                """,
                (timestamp, task_id),
            )
            self._insert_event(session_id, TaskEvent(
                event_id=self._next_event_id(task_id),
                task_id=task_id,
                type="task_failed",
                timestamp=timestamp,
                data={
                    "state": TaskState.FAILED.value,
                    "stage": "failed",
                    "error_code": error_code,
                    "recoverable": True,
                },
            ))
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return self._snapshot(row)

    def cancel_running_task(
        self,
        session_id: str,
        task_id: str,
        timestamp: str,
    ) -> TaskSnapshot:
        """Finish a cooperatively cancelled running task at a safe boundary."""
        with self._lock, self._connection:
            updated = self._connection.execute(
                """
                UPDATE tasks
                SET state = ?, stage = ?, updated_at = ?, finished_at = ?,
                    cancel_requested = 1, lease_owner = NULL,
                    lease_expires_at = NULL,
                    result_json = ?
                WHERE task_id = ? AND session_id = ?
                  AND state IN (?, ?)
                """,
                (
                    TaskState.CANCELLED.value,
                    "cancelled",
                    timestamp,
                    timestamp,
                    json.dumps({
                        "error_code": "CANCELLED_BY_USER",
                        "message": "任务已按用户请求取消。",
                    }, ensure_ascii=False),
                    task_id,
                    session_id,
                    TaskState.RUNNING.value,
                    TaskState.CANCEL_REQUESTED.value,
                ),
            )
            if updated.rowcount != 1:
                current = self._connection.execute(
                    "SELECT * FROM tasks WHERE task_id = ? AND session_id = ?",
                    (task_id, session_id),
                ).fetchone()
                if (
                    current is not None
                    and TaskState(current["state"])
                    is TaskState.CANCELLED
                ):
                    return self._snapshot(current)
                raise TaskNotFound(task_id)
            self._connection.execute(
                """
                UPDATE task_attempts
                SET ended_at = ?, outcome = 'cancelled'
                WHERE task_id = ? AND ended_at IS NULL
                """,
                (timestamp, task_id),
            )
            self._insert_event(session_id, TaskEvent(
                event_id=self._next_event_id(task_id),
                task_id=task_id,
                type="task_cancelled",
                timestamp=timestamp,
                data={"state": "cancelled", "stage": "cancelled"},
            ))
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return self._snapshot(row)

    def append_task_event(
        self,
        session_id: str,
        task_id: str,
        event_type: str,
        timestamp: str,
        data: Dict[str, Any],
    ) -> TaskEvent:
        """Append one observer event after rechecking task ownership."""
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT task_id FROM tasks WHERE task_id = ? AND session_id = ?",
                (task_id, session_id),
            ).fetchone()
            if row is None:
                raise TaskNotFound(task_id)
            event = TaskEvent(
                event_id=self._next_event_id(task_id),
                task_id=task_id,
                type=event_type,
                timestamp=timestamp,
                data=data,
            )
            self._insert_event(session_id, event)
        return event

    def upsert_task_step(
        self,
        snapshot: TaskStepSnapshot,
        timestamp: str,
    ) -> TaskStepSnapshot:
        """Persist an externally observable plan step state."""
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO task_steps (
                    step_id, task_id, ordinal, module_name, label, state,
                    depends_on_json, result_json, error_code, error_message,
                    started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id, step_id) DO UPDATE SET
                    ordinal = excluded.ordinal,
                    module_name = excluded.module_name,
                    label = excluded.label,
                    state = excluded.state,
                    depends_on_json = excluded.depends_on_json,
                    result_json = excluded.result_json,
                    error_code = excluded.error_code,
                    error_message = excluded.error_message,
                    started_at = COALESCE(task_steps.started_at, excluded.started_at),
                    finished_at = excluded.finished_at
                """,
                (
                    snapshot.step_id,
                    snapshot.task_id,
                    snapshot.ordinal,
                    snapshot.module_name,
                    snapshot.label,
                    snapshot.state,
                    json.dumps(snapshot.depends_on, ensure_ascii=False),
                    (
                        json.dumps(snapshot.result, ensure_ascii=False, sort_keys=True)
                        if snapshot.result is not None
                        else None
                    ),
                    snapshot.error_code,
                    snapshot.error_message,
                    timestamp if snapshot.state == "running" else None,
                    timestamp if snapshot.state in {"completed", "failed", "skipped"} else None,
                ),
            )
        return snapshot

    def list_task_steps(
        self,
        session_id: str,
        task_id: str,
    ) -> List[TaskStepSnapshot]:
        """List plan steps after enforcing task ownership."""
        self.get_task(session_id, task_id)
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM task_steps WHERE task_id = ? ORDER BY ordinal",
                (task_id,),
            ).fetchall()
        return [self._task_step(row) for row in rows]

    def create_artifact(self, snapshot: ArtifactSnapshot) -> ArtifactSnapshot:
        """Persist one completed artifact file's metadata."""
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO artifacts (
                    artifact_id, session_id, task_id, step_id, kind,
                    storage_key, media_type, size_bytes, sha256, width,
                    height, created_at, expires_at, deleted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.artifact_id,
                    snapshot.session_id,
                    snapshot.task_id,
                    snapshot.step_id,
                    snapshot.kind,
                    snapshot.storage_key,
                    snapshot.media_type,
                    snapshot.size_bytes,
                    snapshot.sha256,
                    snapshot.width,
                    snapshot.height,
                    snapshot.created_at,
                    snapshot.expires_at,
                    snapshot.deleted_at,
                ),
            )
        return snapshot

    def get_artifact(
        self,
        session_id: str,
        artifact_id: str,
    ) -> ArtifactSnapshot:
        """Get one artifact while enforcing session ownership."""
        with self._lock:
            row = self._connection.execute(
                """
                SELECT * FROM artifacts
                WHERE artifact_id = ? AND session_id = ? AND deleted_at IS NULL
                """,
                (artifact_id, session_id),
            ).fetchone()
        if row is None:
            raise ArtifactNotFound(artifact_id)
        return self._artifact(row)

    def list_artifacts(
        self,
        session_id: str,
        task_id: str,
    ) -> List[ArtifactSnapshot]:
        """List all artifacts for one session-owned task."""
        self.get_task(session_id, task_id)
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM artifacts
                WHERE task_id = ? AND session_id = ? AND deleted_at IS NULL
                ORDER BY created_at, artifact_id
                """,
                (task_id, session_id),
            ).fetchall()
        return [self._artifact(row) for row in rows]

    def record_worker_heartbeat(
        self,
        heartbeat: WorkerHeartbeat,
        process_started_at: Optional[str] = None,
    ) -> WorkerHeartbeat:
        """Upsert the latest liveness and registry summary for a Worker."""
        started = process_started_at or heartbeat.last_seen_at
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO worker_heartbeats (
                    worker_id, process_started_at, last_seen_at, status,
                    current_task_id, current_step_id, loaded_module,
                    registry_json, version, code_identity, runtime_mode,
                    artifact_paths_verified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(worker_id) DO UPDATE SET
                    last_seen_at = excluded.last_seen_at,
                    status = excluded.status,
                    current_task_id = excluded.current_task_id,
                    current_step_id = excluded.current_step_id,
                    loaded_module = excluded.loaded_module,
                    registry_json = excluded.registry_json,
                    version = excluded.version,
                    code_identity = excluded.code_identity,
                    runtime_mode = excluded.runtime_mode,
                    artifact_paths_verified = excluded.artifact_paths_verified
                """,
                (
                    heartbeat.worker_id,
                    started,
                    heartbeat.last_seen_at,
                    heartbeat.status,
                    heartbeat.current_task_id,
                    heartbeat.current_step_id,
                    heartbeat.loaded_module,
                    json.dumps(heartbeat.registry, ensure_ascii=False),
                    heartbeat.version,
                    heartbeat.code_identity,
                    heartbeat.runtime_mode,
                    int(heartbeat.artifact_paths_verified),
                ),
            )
        return heartbeat

    def latest_worker_heartbeat(self) -> Optional[WorkerHeartbeat]:
        """Return the most recently observed Worker without probing CUDA."""
        with self._lock:
            row = self._connection.execute(
                """
                SELECT * FROM worker_heartbeats
                ORDER BY last_seen_at DESC LIMIT 1
                """
            ).fetchone()
        return self._heartbeat(row) if row is not None else None

    def renew_lease(
        self,
        worker_id: str,
        task_id: str,
        timestamp: str,
        lease_seconds: int = 30,
    ) -> bool:
        """Extend only the lease currently owned by this Worker."""
        expires = (
            datetime.fromisoformat(timestamp)
            + timedelta(seconds=max(lease_seconds, 5))
        ).isoformat()
        with self._lock, self._connection:
            updated = self._connection.execute(
                """
                UPDATE tasks SET lease_expires_at = ?, updated_at = ?
                WHERE task_id = ? AND lease_owner = ?
                  AND state IN (?, ?)
                """,
                (
                    expires,
                    timestamp,
                    task_id,
                    worker_id,
                    TaskState.RUNNING.value,
                    TaskState.CANCEL_REQUESTED.value,
                ),
            )
            self._connection.execute(
                """
                UPDATE task_attempts SET lease_expires_at = ?
                WHERE task_id = ? AND worker_id = ? AND ended_at IS NULL
                """,
                (expires, task_id, worker_id),
            )
        return updated.rowcount == 1

    def recover_expired_leases(self, timestamp: str) -> List[str]:
        """Mark tasks with expired Worker leases as explicitly interrupted."""
        recovered: List[str] = []
        with self._lock, self._connection:
            rows = self._connection.execute(
                """
                SELECT * FROM tasks
                WHERE state IN (?, ?) AND lease_expires_at < ?
                """,
                (
                    TaskState.RUNNING.value,
                    TaskState.CANCEL_REQUESTED.value,
                    timestamp,
                ),
            ).fetchall()
            for row in rows:
                task_id = str(row["task_id"])
                self._connection.execute(
                    """
                    UPDATE tasks
                    SET state = ?, stage = ?, updated_at = ?, finished_at = ?,
                        lease_owner = NULL, lease_expires_at = NULL,
                        result_json = ?
                    WHERE task_id = ?
                    """,
                    (
                        TaskState.INTERRUPTED.value,
                        "interrupted",
                        timestamp,
                        timestamp,
                        json.dumps({
                            "error_code": "WORKER_LEASE_EXPIRED",
                            "message": "Worker 心跳中断，请显式重试任务。",
                        }, ensure_ascii=False),
                        task_id,
                    ),
                )
                self._connection.execute(
                    """
                    UPDATE task_attempts
                    SET ended_at = ?, outcome = 'interrupted'
                    WHERE task_id = ? AND ended_at IS NULL
                    """,
                    (timestamp, task_id),
                )
                self._insert_event(str(row["session_id"]), TaskEvent(
                    event_id=self._next_event_id(task_id),
                    task_id=task_id,
                    type="task_interrupted",
                    timestamp=timestamp,
                    data={
                        "state": TaskState.INTERRUPTED.value,
                        "stage": "interrupted",
                        "error_code": "WORKER_LEASE_EXPIRED",
                    },
                ))
                recovered.append(task_id)
        return recovered

    def _transition_with_event(
        self,
        session_id: str,
        task_id: str,
        expected_states: Tuple[TaskState, ...],
        state: TaskState,
        stage: str,
        timestamp: str,
        event_type: str,
    ) -> TaskSnapshot:
        placeholders = ",".join("?" for _ in expected_states)
        with self._lock, self._connection:
            current = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ? AND session_id = ?",
                (task_id, session_id),
            ).fetchone()
            if current is None:
                raise TaskNotFound(task_id)
            if TaskState(current["state"]) is state:
                return self._snapshot(current)
            updated = self._connection.execute(
                f"""
                UPDATE tasks
                SET state = ?, stage = ?, updated_at = ?
                WHERE task_id = ? AND session_id = ?
                  AND state IN ({placeholders})
                """,
                (
                    state.value,
                    stage,
                    timestamp,
                    task_id,
                    session_id,
                    *(item.value for item in expected_states),
                ),
            )
            if updated.rowcount != 1:
                return self._snapshot(current)
            self._insert_event(session_id, TaskEvent(
                event_id=self._next_event_id(task_id),
                task_id=task_id,
                type=event_type,
                timestamp=timestamp,
                data={"state": state.value, "stage": stage},
            ))
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return self._snapshot(row)

    def _next_event_id(self, task_id: str) -> int:
        row = self._connection.execute(
            "SELECT COALESCE(MAX(event_id), 0) + 1 AS value "
            "FROM task_events WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        return int(row["value"])

    def _ensure_task_columns(self) -> None:
        """Forward-migrate foundation databases without destructive rebuilds."""
        columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(tasks)")
        }
        additions = {
            "source": "TEXT NOT NULL DEFAULT 'conversation'",
            "requested_module": "TEXT",
            "parameters_json": "TEXT NOT NULL DEFAULT '{}'",
            "retry_of_task_id": "TEXT",
            "retry_mode": "TEXT NOT NULL DEFAULT 'full'",
            "priority": "INTEGER NOT NULL DEFAULT 0",
            "queue_seq": "INTEGER",
            "lease_owner": "TEXT",
            "lease_expires_at": "TEXT",
            "attempt_count": "INTEGER NOT NULL DEFAULT 0",
            "started_at": "TEXT",
            "finished_at": "TEXT",
        }
        for name, declaration in additions.items():
            if name not in columns:
                self._connection.execute(
                    f"ALTER TABLE tasks ADD COLUMN {name} {declaration}"
                )

    def _ensure_heartbeat_columns(self) -> None:
        """Forward-migrate Worker identity without rebuilding the database."""
        columns = {
            str(row["name"])
            for row in self._connection.execute(
                "PRAGMA table_info(worker_heartbeats)"
            )
        }
        if "runtime_mode" not in columns:
            self._connection.execute(
                "ALTER TABLE worker_heartbeats "
                "ADD COLUMN runtime_mode TEXT NOT NULL DEFAULT 'real'"
            )
        if "artifact_paths_verified" not in columns:
            self._connection.execute(
                "ALTER TABLE worker_heartbeats ADD COLUMN "
                "artifact_paths_verified INTEGER NOT NULL DEFAULT 0"
            )

    def _ensure_task_step_identity(self) -> bool:
        """Migrate legacy globally unique step IDs to task-local identity."""
        primary_key = [
            str(row["name"])
            for row in sorted(
                self._connection.execute("PRAGMA table_info(task_steps)"),
                key=lambda row: int(row["pk"] or 0),
            )
            if int(row["pk"] or 0) > 0
        ]
        if primary_key == ["task_id", "step_id"]:
            return False

        self._connection.executescript("""
            BEGIN IMMEDIATE;
            CREATE TABLE task_steps_v2 (
                step_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                ordinal INTEGER NOT NULL,
                module_name TEXT NOT NULL,
                label TEXT NOT NULL,
                state TEXT NOT NULL,
                depends_on_json TEXT NOT NULL DEFAULT '[]',
                result_json TEXT,
                error_code TEXT,
                error_message TEXT,
                started_at TEXT,
                finished_at TEXT,
                PRIMARY KEY(task_id, step_id),
                FOREIGN KEY(task_id) REFERENCES tasks(task_id) ON DELETE CASCADE
            );
            INSERT INTO task_steps_v2 (
                step_id, task_id, ordinal, module_name, label, state,
                depends_on_json, result_json, error_code, error_message,
                started_at, finished_at
            )
            SELECT
                step_id, task_id, ordinal, module_name, label, state,
                depends_on_json, result_json, error_code, error_message,
                started_at, finished_at
            FROM task_steps;
            DROP TABLE task_steps;
            ALTER TABLE task_steps_v2 RENAME TO task_steps;
            CREATE INDEX idx_task_steps_task_ordinal
                ON task_steps(task_id, ordinal);
            INSERT OR IGNORE INTO schema_migrations(version, name, applied_at)
            VALUES (2, 'task_local_step_identity', CURRENT_TIMESTAMP);
            COMMIT;
        """)
        return True

    def _backfill_task_steps_from_events(self) -> None:
        """Recover legacy steps that were hidden by global ID collisions."""
        records: Dict[Tuple[str, str], Dict[str, Any]] = {}
        rows = self._connection.execute(
            """
            SELECT task_id, type, timestamp, data_json
            FROM task_events
            WHERE type IN (
                'plan_created', 'step_started', 'step_completed',
                'step_failed', 'step_skipped', 'step_reused'
            )
            ORDER BY task_id, event_id
            """
        ).fetchall()
        terminal_states = {
            "step_completed": "completed",
            "step_failed": "failed",
            "step_skipped": "skipped",
            "step_reused": "reused",
        }

        for row in rows:
            task_id = str(row["task_id"])
            event_type = str(row["type"])
            timestamp = str(row["timestamp"])
            try:
                data = json.loads(row["data_json"])
            except (TypeError, json.JSONDecodeError):
                continue

            if event_type == "plan_created":
                steps = data.get("steps")
                if not isinstance(steps, list):
                    continue
                for ordinal, item in enumerate(steps):
                    if not isinstance(item, dict):
                        continue
                    step_id = item.get("step_id")
                    module_name = item.get("module_name")
                    if not isinstance(step_id, str) or not isinstance(
                        module_name,
                        str,
                    ):
                        continue
                    records[(task_id, step_id)] = {
                        "ordinal": ordinal,
                        "module_name": module_name,
                        "label": module_name,
                        "state": "pending",
                        "depends_on": item.get("depends_on") or [],
                        "error_code": None,
                        "started_at": None,
                        "finished_at": None,
                    }
                continue

            step_id = data.get("step_id")
            module_name = data.get("module_name")
            if not isinstance(step_id, str) or not isinstance(
                module_name,
                str,
            ):
                continue
            record = records.setdefault((task_id, step_id), {
                "ordinal": 0,
                "module_name": module_name,
                "label": module_name,
                "state": "pending",
                "depends_on": [],
                "error_code": None,
                "started_at": None,
                "finished_at": None,
            })
            if event_type == "step_started":
                record["state"] = "running"
                record["started_at"] = timestamp
            elif event_type in terminal_states:
                record["state"] = terminal_states[event_type]
                record["finished_at"] = timestamp
                record["error_code"] = data.get("error_code")

        for (task_id, step_id), record in records.items():
            self._connection.execute(
                """
                INSERT INTO task_steps (
                    step_id, task_id, ordinal, module_name, label, state,
                    depends_on_json, result_json, error_code, error_message,
                    started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?, ?)
                ON CONFLICT(task_id, step_id) DO UPDATE SET
                    ordinal = excluded.ordinal,
                    module_name = excluded.module_name,
                    state = excluded.state,
                    depends_on_json = excluded.depends_on_json,
                    error_code = COALESCE(
                        excluded.error_code,
                        task_steps.error_code
                    ),
                    started_at = COALESCE(
                        excluded.started_at,
                        task_steps.started_at
                    ),
                    finished_at = COALESCE(
                        excluded.finished_at,
                        task_steps.finished_at
                    )
                """,
                (
                    step_id,
                    task_id,
                    int(record["ordinal"]),
                    str(record["module_name"]),
                    str(record["label"]),
                    str(record["state"]),
                    json.dumps(record["depends_on"], ensure_ascii=False),
                    record["error_code"],
                    record["started_at"],
                    record["finished_at"],
                ),
            )

    def _ensure_task_step_backfill(self, *, force: bool = False) -> None:
        """Run the event backfill once, retrying after interrupted migrations."""
        applied = self._connection.execute(
            "SELECT 1 FROM schema_migrations WHERE version = 3"
        ).fetchone()
        if applied is not None and not force:
            return
        self._backfill_task_steps_from_events()
        self._connection.execute(
            """
            INSERT OR REPLACE INTO schema_migrations(version, name, applied_at)
            VALUES (3, 'task_step_event_backfill', CURRENT_TIMESTAMP)
            """
        )

    def _insert_event(self, session_id: str, event: TaskEvent) -> None:
        self._connection.execute(
            """
            INSERT INTO task_events (
                task_id, event_id, session_id, type, timestamp, data_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event.task_id,
                event.event_id,
                session_id,
                event.type,
                event.timestamp,
                json.dumps(event.data, ensure_ascii=False, sort_keys=True),
            ),
        )

    @staticmethod
    def _snapshot(row: sqlite3.Row) -> TaskSnapshot:
        return TaskSnapshot(
            task_id=str(row["task_id"]),
            session_id=str(row["session_id"]),
            conversation_id=str(row["conversation_id"]),
            content=str(row["content"]),
            asset_roles=tuple(tuple(item) for item in json.loads(
                row["asset_roles_json"]
            )),
            client_request_id=str(row["client_request_id"]),
            state=TaskState(row["state"]),
            stage=str(row["stage"]),
            cancel_requested=bool(row["cancel_requested"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            result=(
                json.loads(row["result_json"])
                if row["result_json"] is not None
                else None
            ),
            source=str(row["source"]),
            requested_module=(
                str(row["requested_module"])
                if row["requested_module"] is not None
                else None
            ),
            parameters=json.loads(row["parameters_json"] or "{}"),
            retry_of_task_id=(
                str(row["retry_of_task_id"])
                if row["retry_of_task_id"] is not None
                else None
            ),
            retry_mode=str(row["retry_mode"]),
        )

    @staticmethod
    def _event(row: sqlite3.Row) -> TaskEvent:
        return TaskEvent(
            event_id=int(row["event_id"]),
            task_id=str(row["task_id"]),
            type=str(row["type"]),
            timestamp=str(row["timestamp"]),
            data=json.loads(row["data_json"]),
        )

    def _insert_message(self, message: MessageSnapshot) -> None:
        self._connection.execute(
            """
            INSERT INTO messages (
                message_id, conversation_id, role, content,
                assets_json, task_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message.message_id,
                message.conversation_id,
                message.role,
                message.content,
                json.dumps(message.asset_roles, ensure_ascii=False),
                message.task_id,
                message.created_at,
            ),
        )

    @staticmethod
    def _session(row: sqlite3.Row) -> SessionSnapshot:
        return SessionSnapshot(
            session_id=str(row["session_id"]),
            locale=str(row["locale"]),
            created_at=str(row["created_at"]),
            expires_at=str(row["expires_at"]),
            revoked_at=(
                str(row["revoked_at"])
                if row["revoked_at"] is not None
                else None
            ),
        )

    @staticmethod
    def _conversation(row: sqlite3.Row) -> ConversationSnapshot:
        return ConversationSnapshot(
            conversation_id=str(row["conversation_id"]),
            session_id=str(row["session_id"]),
            title=str(row["title"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            deleted_at=(
                str(row["deleted_at"])
                if row["deleted_at"] is not None
                else None
            ),
        )

    @staticmethod
    def _message(row: sqlite3.Row) -> MessageSnapshot:
        return MessageSnapshot(
            message_id=str(row["message_id"]),
            conversation_id=str(row["conversation_id"]),
            role=str(row["role"]),
            content=str(row["content"]),
            asset_roles=tuple(
                tuple(item) for item in json.loads(row["assets_json"] or "[]")
            ),
            task_id=(str(row["task_id"]) if row["task_id"] is not None else None),
            created_at=str(row["created_at"]),
        )

    @staticmethod
    def _asset(row: sqlite3.Row) -> AssetSnapshot:
        return AssetSnapshot(
            asset_id=str(row["asset_id"]),
            session_id=str(row["session_id"]),
            status=str(row["status"]),
            original_filename=str(row["original_filename"]),
            storage_key=str(row["storage_key"]),
            media_type=str(row["media_type"]),
            size_bytes=int(row["size_bytes"]),
            sha256=str(row["sha256"]),
            width=int(row["width"]),
            height=int(row["height"]),
            bands=int(row["bands"]),
            created_at=str(row["created_at"]),
            expires_at=(
                str(row["expires_at"])
                if row["expires_at"] is not None
                else None
            ),
            deleted_at=(
                str(row["deleted_at"])
                if row["deleted_at"] is not None
                else None
            ),
        )

    @staticmethod
    def _task_step(row: sqlite3.Row) -> TaskStepSnapshot:
        return TaskStepSnapshot(
            step_id=str(row["step_id"]),
            task_id=str(row["task_id"]),
            ordinal=int(row["ordinal"]),
            module_name=str(row["module_name"]),
            label=str(row["label"]),
            state=str(row["state"]),
            depends_on=tuple(json.loads(row["depends_on_json"] or "[]")),
            result=(
                json.loads(row["result_json"])
                if row["result_json"] is not None
                else None
            ),
            error_code=(
                str(row["error_code"])
                if row["error_code"] is not None
                else None
            ),
            error_message=(
                str(row["error_message"])
                if row["error_message"] is not None
                else None
            ),
        )

    @staticmethod
    def _artifact(row: sqlite3.Row) -> ArtifactSnapshot:
        return ArtifactSnapshot(
            artifact_id=str(row["artifact_id"]),
            session_id=str(row["session_id"]),
            task_id=str(row["task_id"]),
            step_id=(str(row["step_id"]) if row["step_id"] is not None else None),
            kind=str(row["kind"]),
            storage_key=str(row["storage_key"]),
            media_type=str(row["media_type"]),
            size_bytes=int(row["size_bytes"]),
            sha256=str(row["sha256"]),
            width=(int(row["width"]) if row["width"] is not None else None),
            height=(int(row["height"]) if row["height"] is not None else None),
            created_at=str(row["created_at"]),
            expires_at=(
                str(row["expires_at"])
                if row["expires_at"] is not None
                else None
            ),
            deleted_at=(
                str(row["deleted_at"])
                if row["deleted_at"] is not None
                else None
            ),
        )

    @staticmethod
    def _heartbeat(row: sqlite3.Row) -> WorkerHeartbeat:
        return WorkerHeartbeat(
            worker_id=str(row["worker_id"]),
            status=str(row["status"]),
            last_seen_at=str(row["last_seen_at"]),
            current_task_id=(
                str(row["current_task_id"])
                if row["current_task_id"] is not None
                else None
            ),
            current_step_id=(
                str(row["current_step_id"])
                if row["current_step_id"] is not None
                else None
            ),
            loaded_module=(
                str(row["loaded_module"])
                if row["loaded_module"] is not None
                else None
            ),
            registry=tuple(json.loads(row["registry_json"] or "[]")),
            version=str(row["version"]),
            code_identity=str(row["code_identity"]),
            runtime_mode=str(row["runtime_mode"]),
            artifact_paths_verified=bool(row["artifact_paths_verified"]),
        )
