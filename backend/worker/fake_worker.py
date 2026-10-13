"""Deterministic worker for API development and CI."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable, Dict

from backend.domain.models import TaskSnapshot
from backend.infrastructure.sqlite_store import SQLiteStore


logger = logging.getLogger(__name__)


class FakeWorker:
    """Execute queued tasks without importing CUDA or model modules."""

    def __init__(
        self,
        store: SQLiteStore,
        executor: Callable[[TaskSnapshot], Dict[str, Any]],
        worker_id: str = "fake-worker",
    ):
        self.store = store
        self.executor = executor
        self.worker_id = worker_id

    def run_once(self) -> bool:
        """Execute at most one durable task and report whether work existed."""
        task = self.store.claim_next_task(self.worker_id, self._now())
        if task is None:
            return False
        try:
            result = self.executor(task)
        except Exception:
            logger.exception("Fake worker task %s failed", task.task_id)
            self.store.fail_task(
                task.session_id,
                task.task_id,
                "EXECUTION_FAILED",
                "任务执行失败，请查看服务端日志。",
                self._now(),
            )
        else:
            self.store.complete_task(
                task.session_id,
                task.task_id,
                result,
                self._now(),
            )
        return True

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
