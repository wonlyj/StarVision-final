"""Task submission and cancellation use cases."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from backend.domain.errors import (
    IdempotencyConflict,
    InvalidTaskState,
)
from backend.domain.models import (
    MessageSnapshot,
    TaskEvent,
    TaskSnapshot,
    TaskState,
)
from backend.infrastructure.sqlite_store import SQLiteStore


@dataclass(frozen=True)
class CreateTaskCommand:
    """Validated logical input for one task submission."""

    session_id: str
    conversation_id: str
    content: str
    asset_roles: Tuple[Tuple[str, str], ...]
    client_request_id: str
    source: str = "conversation"
    requested_module: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    retry_of_task_id: Optional[str] = None
    retry_mode: str = "full"
    persist_user_message: bool = False


class TaskService:
    """Expose task behavior independently from HTTP and GPU execution."""

    def __init__(
        self,
        store: SQLiteStore,
        max_pending_tasks: int = 64,
        max_pending_tasks_per_session: int = 4,
        max_submissions_per_minute: int = 30,
    ) -> None:
        self.store = store
        self.max_pending_tasks = max_pending_tasks
        self.max_pending_tasks_per_session = max_pending_tasks_per_session
        self.max_submissions_per_minute = max_submissions_per_minute

    def create_task(self, command: CreateTaskCommand) -> TaskSnapshot:
        """Create one accepted task or return its idempotent predecessor."""
        request_hash = self._request_hash(command)
        existing = self.store.find_by_idempotency_key(
            command.session_id,
            command.client_request_id,
        )
        if existing is not None:
            snapshot, existing_hash = existing
            if existing_hash != request_hash:
                raise IdempotencyConflict(command.client_request_id)
            return snapshot

        now = datetime.now(timezone.utc)
        recent_since = (now - timedelta(minutes=1)).isoformat()
        timestamp = now.isoformat()
        task_id = f"tsk_{uuid4().hex}"
        snapshot = TaskSnapshot(
            task_id=task_id,
            session_id=command.session_id,
            conversation_id=command.conversation_id,
            content=command.content,
            asset_roles=command.asset_roles,
            client_request_id=command.client_request_id,
            state=TaskState.ACCEPTED,
            stage="received",
            cancel_requested=False,
            created_at=timestamp,
            updated_at=timestamp,
            source=command.source,
            requested_module=command.requested_module,
            parameters=command.parameters or {},
            retry_of_task_id=command.retry_of_task_id,
            retry_mode=command.retry_mode,
        )
        event = TaskEvent(
            event_id=1,
            task_id=task_id,
            type="task_received",
            timestamp=timestamp,
            data={"state": TaskState.ACCEPTED.value, "stage": "received"},
        )
        message = None
        if command.persist_user_message:
            message = MessageSnapshot(
                message_id=f"msg_{uuid4().hex}",
                conversation_id=command.conversation_id,
                role="user",
                content=command.content,
                asset_roles=command.asset_roles,
                task_id=task_id,
                created_at=timestamp,
            )
        return self.store.create_task(
            snapshot,
            request_hash,
            event,
            user_message=message,
            max_pending_tasks=self.max_pending_tasks,
            max_pending_tasks_per_session=(
                self.max_pending_tasks_per_session
            ),
            recent_since=recent_since,
            max_recent_tasks=self.max_submissions_per_minute,
        )

    def get_task(self, session_id: str, task_id: str) -> TaskSnapshot:
        """Get the authoritative snapshot for a session-owned task."""
        return self.store.get_task(session_id, task_id)

    def list_tasks(
        self,
        session_id: str,
        limit: int = 20,
    ) -> List[TaskSnapshot]:
        """List newest session-owned tasks, including direct executions."""
        return self.store.list_tasks(session_id, limit)

    def find_module_replay(
        self,
        session_id: str,
        client_request_id: str,
        module_name: str,
        asset_roles: Tuple[Tuple[str, str], ...],
        parameters: Dict[str, Any],
        conversation_id: Optional[str],
    ) -> Optional[TaskSnapshot]:
        """Resolve a direct replay before creating its implicit conversation."""
        existing = self.store.find_by_idempotency_key(
            session_id,
            client_request_id,
        )
        if existing is None:
            return None
        snapshot, _request_hash = existing
        matches = all((
            snapshot.source == "module_execution",
            snapshot.requested_module == module_name,
            snapshot.asset_roles == asset_roles,
            dict(snapshot.parameters or {}) == parameters,
            conversation_id is None
            or snapshot.conversation_id == conversation_id,
        ))
        if not matches:
            raise IdempotencyConflict(client_request_id)
        return snapshot

    def list_events(
        self,
        session_id: str,
        task_id: str,
        after_event_id: int = 0,
    ) -> List[TaskEvent]:
        """Get ordered committed events after a cursor."""
        return self.store.list_events(session_id, task_id, after_event_id)

    def cancel_task(self, session_id: str, task_id: str) -> TaskSnapshot:
        """Request cancellation with semantics appropriate to current state."""
        return self.store.request_cancellation(
            session_id,
            task_id,
            self._now(),
        )

    def queue_task(self, session_id: str, task_id: str) -> TaskSnapshot:
        """Validate the ownership boundary and place a task in the queue."""
        return self.store.queue_task(session_id, task_id, self._now())

    def retry_task(
        self,
        session_id: str,
        task_id: str,
        client_request_id: str,
        mode: str = "full",
    ) -> TaskSnapshot:
        """Create an auditable new attempt from a failed terminal task."""
        original = self.get_task(session_id, task_id)
        if original.state not in {
            TaskState.FAILED,
            TaskState.PARTIAL,
            TaskState.INTERRUPTED,
        }:
            raise InvalidTaskState(original.state.value)
        if mode not in {"full", "failed_steps"}:
            raise InvalidTaskState(mode)
        retried = self.create_task(CreateTaskCommand(
            session_id=session_id,
            conversation_id=original.conversation_id,
            content=original.content,
            asset_roles=original.asset_roles,
            client_request_id=client_request_id,
            source=original.source,
            requested_module=original.requested_module,
            parameters=dict(original.parameters or {}),
            retry_of_task_id=original.task_id,
            retry_mode=mode,
        ))
        return self.queue_task(session_id, retried.task_id)

    @staticmethod
    def _request_hash(command: CreateTaskCommand) -> str:
        payload = json.dumps(
            {
                "conversation_id": command.conversation_id,
                "content": command.content,
                "asset_roles": command.asset_roles,
                "source": command.source,
                "requested_module": command.requested_module,
                "parameters": command.parameters or {},
                "retry_of_task_id": command.retry_of_task_id,
                "retry_mode": command.retry_mode,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
