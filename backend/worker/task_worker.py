"""Single-GPU durable Worker with heartbeat, lease, and recovery."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from threading import Event, Thread
from typing import Sequence

from backend.application.resource_services import AssetService
from backend.domain.execution import (
    ExecutionRequest,
    ModuleExecutionFailure,
    TaskExecutor,
)
from backend.domain.models import TaskState, WorkerHeartbeat
from backend.infrastructure.sqlite_store import SQLiteStore
from backend.worker.execution_support import (
    StoreCancellationToken,
    StoreExecutionObserver,
    ExecutionTimedOut,
)
from orchestrator.src.execution import ExecutionStep, TaskPlan
from orchestrator.src.execution_hooks import ExecutionCancelled


logger = logging.getLogger(__name__)


class TaskWorker:
    """Execute one queued task at a time and own the only model runtime."""

    def __init__(
        self,
        store: SQLiteStore,
        asset_service: AssetService,
        executor: TaskExecutor,
        worker_id: str = "starvision-gpu-worker",
        lease_seconds: int = 30,
        heartbeat_seconds: float = 5.0,
        runtime_mode: str = "real",
        artifact_paths_verified: bool = False,
        task_timeout_seconds: float = 900,
    ) -> None:
        self.store = store
        self.asset_service = asset_service
        self.executor = executor
        self.worker_id = worker_id
        self.lease_seconds = lease_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.runtime_mode = runtime_mode
        self.artifact_paths_verified = artifact_paths_verified
        self.task_timeout_seconds = task_timeout_seconds
        self.process_started_at = self._now()
        self.current_step_id: str | None = None
        self.active_module: str | None = None
        self.last_active_module: str | None = None
        self.code_identity = os.environ.get(
            "STARVISION_CODE_IDENTITY",
            "unknown",
        )

    def run_once(self) -> bool:
        """Recover stale work, execute at most one task, and refresh heartbeat."""
        now = self._now()
        self.store.recover_expired_leases(now)
        self._heartbeat("idle", None)
        task = self.store.claim_next_task(
            self.worker_id,
            now,
            lease_seconds=self.lease_seconds,
        )
        if task is None:
            return False

        self.active_module = task.requested_module
        self._heartbeat("busy", task.task_id)
        keeper = _LeaseKeeper(self, task.task_id)
        keeper.start()
        try:
            images = {
                role: self.asset_service.resolve_path(task.session_id, asset_id)
                for asset_id, role in task.asset_roles
            }
            previous_result = None
            if task.retry_mode == "failed_steps" and task.retry_of_task_id:
                previous = self.store.get_task(
                    task.session_id,
                    task.retry_of_task_id,
                )
                previous_result = previous.result
            cancellation = StoreCancellationToken(
                self.store,
                task,
                timeout_seconds=self.task_timeout_seconds,
            )
            observer = _WorkerExecutionObserver(
                self,
                StoreExecutionObserver(self.store, task),
                task.task_id,
            )
            outcome = self.executor.execute(
                ExecutionRequest(
                    task=task,
                    images=images,
                    previous_result=previous_result,
                ),
                observer,
                cancellation,
            )
            cancellation.raise_if_cancelled()
            terminal = (
                TaskState.PARTIAL
                if outcome.metadata.get("partial")
                else TaskState.COMPLETED
            )
            self.store.complete_task(
                task.session_id,
                task.task_id,
                outcome.to_task_result(),
                self._now(),
                terminal_state=terminal,
            )
        except ExecutionTimedOut:
            self.store.fail_task(
                task.session_id,
                task.task_id,
                "TASK_TIMEOUT",
                "任务超过服务端允许的最长执行时间。",
                self._now(),
            )
        except ExecutionCancelled:
            self.store.cancel_running_task(
                task.session_id,
                task.task_id,
                self._now(),
            )
        except ModuleExecutionFailure as error:
            logger.warning("Task %s failed: %s", task.task_id, error)
            self.store.fail_task(
                task.session_id,
                task.task_id,
                error.code,
                "模块执行失败，请查看受保护的服务端日志。",
                self._now(),
            )
        except Exception:
            logger.exception("Worker task %s failed", task.task_id)
            self.store.fail_task(
                task.session_id,
                task.task_id,
                "EXECUTION_FAILED",
                "任务执行失败，请查看受保护的服务端日志。",
                self._now(),
            )
        finally:
            keeper.stop()
            release = getattr(
                self.executor,
                "release_task_resources",
                None,
            )
            if callable(release):
                try:
                    release()
                except Exception:
                    logger.exception(
                        "Worker task %s resource release failed",
                        task.task_id,
                    )
            self.current_step_id = None
            self.active_module = None
            self._heartbeat("idle", None)
        return True

    def _heartbeat(self, status: str, task_id: str | None) -> None:
        loaded_module = self._reported_module(status)
        self.store.record_worker_heartbeat(
            WorkerHeartbeat(
                worker_id=self.worker_id,
                status=status,
                last_seen_at=self._now(),
                current_task_id=task_id,
                current_step_id=self.current_step_id,
                loaded_module=loaded_module,
                registry=tuple(self.executor.registry_names),
                version="1.0.0",
                code_identity=self.code_identity,
                runtime_mode=self.runtime_mode,
                artifact_paths_verified=self.artifact_paths_verified,
            ),
            process_started_at=self.process_started_at,
        )

    def _reported_module(self, status: str) -> str | None:
        if status == "busy":
            return self.active_module
        retained = tuple(getattr(self.executor, "loaded_module_names", ()))
        if self.last_active_module in retained:
            return self.last_active_module
        return retained[-1] if retained else None

    def mark_stopping(self) -> None:
        """Publish an honest terminal heartbeat before the Worker exits."""
        self.current_step_id = None
        self.active_module = None
        self._heartbeat("stopping", None)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()


class _LeaseKeeper:
    """Renew a running task lease while a synchronous model call is active."""

    def __init__(self, worker: TaskWorker, task_id: str) -> None:
        self.worker = worker
        self.task_id = task_id
        self._stop_event = Event()
        self._thread = Thread(
            target=self._run,
            name=f"lease-{task_id[-8:]}",
            daemon=True,
        )

    def start(self) -> None:
        """Start periodic lease renewal in a daemon thread."""
        self._thread.start()

    def stop(self) -> None:
        """Stop lease renewal and join the helper thread."""
        self._stop_event.set()
        self._thread.join(timeout=max(self.worker.heartbeat_seconds * 2, 1.0))

    def _run(self) -> None:
        while not self._stop_event.wait(self.worker.heartbeat_seconds):
            timestamp = self.worker._now()
            if not self.worker.store.renew_lease(
                self.worker.worker_id,
                self.task_id,
                timestamp,
                self.worker.lease_seconds,
            ):
                return
            self.worker._heartbeat("busy", self.task_id)


class _WorkerExecutionObserver:
    """Publish active-step identity while preserving durable observations."""

    def __init__(
        self,
        worker: TaskWorker,
        delegate: StoreExecutionObserver,
        task_id: str,
    ) -> None:
        self.worker = worker
        self.delegate = delegate
        self.task_id = task_id

    def on_plan_created(self, plan: Sequence[TaskPlan]) -> None:
        """Persist the execution plan through the durable observer."""
        self.delegate.on_plan_created(plan)

    def on_step_started(self, task: TaskPlan) -> None:
        """Publish the active module before delegating step execution state."""
        self.delegate.on_step_started(task)
        self.worker.current_step_id = task.task_id
        self.worker.active_module = task.tool_name
        self.worker.last_active_module = task.tool_name
        self.worker._heartbeat("busy", self.task_id)

    def on_step_finished(self, step: ExecutionStep) -> None:
        """Clear active-step state after persisting a completed step."""
        self.delegate.on_step_finished(step)
        self.worker.current_step_id = None
        self.worker.active_module = None
        self.worker._heartbeat("busy", self.task_id)

    def on_step_reused(self, step: ExecutionStep) -> None:
        """Persist a reused execution step without changing active-module state."""
        self.delegate.on_step_reused(step)
