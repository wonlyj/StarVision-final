"""Database-backed observer and cancellation adapters for the Worker."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Sequence

from backend.domain.models import TaskSnapshot, TaskStepSnapshot
from backend.infrastructure.sqlite_store import SQLiteStore
from orchestrator.src.execution import ExecutionStep, TaskPlan
from orchestrator.src.execution_hooks import ExecutionCancelled


class ExecutionTimedOut(ExecutionCancelled):
    """Raised at a safe boundary after the configured task deadline."""


class StoreExecutionObserver:
    """Persist plan progress without writing raw Base64 results to events."""

    def __init__(
        self,
        store: SQLiteStore,
        task: TaskSnapshot,
    ) -> None:
        self.store = store
        self.task = task
        self._ordinals: dict[str, int] = {}

    def on_plan_created(self, plan: Sequence[TaskPlan]) -> None:
        """Persist the validated public plan and its ordered steps."""
        self._ordinals = {
            item.task_id: index for index, item in enumerate(plan)
        }
        self.store.append_task_event(
            self.task.session_id,
            self.task.task_id,
            "plan_created",
            self._now(),
            {
                "steps": [
                    {
                        "step_id": item.task_id,
                        "module_name": item.tool_name,
                        "depends_on": list(item.depends_on),
                    }
                    for item in plan
                ]
            },
        )

    def on_step_started(self, task: TaskPlan) -> None:
        """Persist a step-running snapshot and event."""
        timestamp = self._now()
        self.store.upsert_task_step(
            TaskStepSnapshot(
                step_id=task.task_id,
                task_id=self.task.task_id,
                ordinal=self._ordinals.get(task.task_id, 0),
                module_name=task.tool_name,
                label=task.label or task.tool_name,
                state="running",
                depends_on=tuple(task.depends_on),
            ),
            timestamp,
        )
        self.store.append_task_event(
            self.task.session_id,
            self.task.task_id,
            "step_started",
            timestamp,
            {"step_id": task.task_id, "module_name": task.tool_name},
        )

    def on_step_finished(self, step: ExecutionStep) -> None:
        """Persist a newly executed terminal step and public event."""
        timestamp = self._now()
        state = "completed" if step.status == "success" else step.status
        error_code = step.error_type if step.status != "success" else None
        self.store.upsert_task_step(
            TaskStepSnapshot(
                step_id=step.plan.task_id,
                task_id=self.task.task_id,
                ordinal=self._ordinals.get(step.plan.task_id, 0),
                module_name=step.plan.tool_name,
                label=step.plan.label or step.plan.tool_name,
                state=state,
                depends_on=tuple(step.plan.depends_on),
                error_code=error_code,
                error_message=step.error,
            ),
            timestamp,
        )
        event_type = {
            "success": "step_completed",
            "failed": "step_failed",
            "skipped": "step_skipped",
        }.get(step.status, "step_failed")
        data = {
            "step_id": step.plan.task_id,
            "module_name": step.plan.tool_name,
            "duration_ms": step.duration_ms,
        }
        if error_code:
            data["error_code"] = error_code
        self.store.append_task_event(
            self.task.session_id,
            self.task.task_id,
            event_type,
            timestamp,
            data,
        )

    def on_step_reused(self, step: ExecutionStep) -> None:
        """Record a successful step reused by a failed-step retry."""
        timestamp = self._now()
        self.store.upsert_task_step(
            TaskStepSnapshot(
                step_id=step.plan.task_id,
                task_id=self.task.task_id,
                ordinal=self._ordinals.get(step.plan.task_id, 0),
                module_name=step.plan.tool_name,
                label=step.plan.label or step.plan.tool_name,
                state="reused",
                depends_on=tuple(step.plan.depends_on),
            ),
            timestamp,
        )
        self.store.append_task_event(
            self.task.session_id,
            self.task.task_id,
            "step_reused",
            timestamp,
            {
                "step_id": step.plan.task_id,
                "module_name": step.plan.tool_name,
            },
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()


class StoreCancellationToken:
    """Poll the persisted cancellation flag at safe orchestration boundaries."""

    def __init__(
        self,
        store: SQLiteStore,
        task: TaskSnapshot,
        timeout_seconds: float = 900,
    ) -> None:
        self.store = store
        self.task = task
        self.deadline = time.monotonic() + max(timeout_seconds, 0)

    def raise_if_cancelled(self) -> None:
        """Raise on a durable cancellation request or elapsed deadline."""
        if time.monotonic() >= self.deadline:
            raise ExecutionTimedOut("Task soft timeout reached")
        current = self.store.get_task(self.task.session_id, self.task.task_id)
        if current.cancel_requested:
            raise ExecutionCancelled("Task cancellation was requested")
