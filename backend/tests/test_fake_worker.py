"""Behavior tests for the deterministic development worker."""

from __future__ import annotations

from backend.application.task_service import CreateTaskCommand, TaskService
from backend.domain.models import TaskState
from backend.infrastructure.sqlite_store import SQLiteStore
from backend.worker.fake_worker import FakeWorker


def test_fake_worker_executes_one_queued_task_to_completion(tmp_path):
    """A queued task produces observable start and completion states."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    service = TaskService(store)
    task = service.create_task(CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="描述这张遥感影像",
        asset_roles=(("asset-1", "image"),),
        client_request_id="client-request-1",
    ))
    service.queue_task("session-1", task.task_id)
    worker = FakeWorker(
        store,
        executor=lambda queued: {
            "response": f"已处理：{queued.content}",
            "mock": True,
        },
    )

    assert worker.run_once() is True
    completed = service.get_task("session-1", task.task_id)

    assert completed.state is TaskState.COMPLETED
    assert completed.result == {
        "response": "已处理：描述这张遥感影像",
        "mock": True,
    }
    assert [event.type for event in service.list_events(
        "session-1",
        task.task_id,
    )] == [
        "task_received",
        "task_queued",
        "task_started",
        "task_completed",
    ]
    store.close()


def test_fake_worker_reports_no_work_when_queue_is_empty(tmp_path):
    """Polling an empty durable queue is a harmless no-op."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    worker = FakeWorker(store, executor=lambda task: {})

    assert worker.run_once() is False
    store.close()


def test_fake_worker_turns_executor_exception_into_failed_task(tmp_path):
    """An executor error becomes a stable failed state instead of a stuck task."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    service = TaskService(store)
    task = service.create_task(CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="描述这张遥感影像",
        asset_roles=(("asset-1", "image"),),
        client_request_id="client-request-1",
    ))
    service.queue_task("session-1", task.task_id)

    def fail(_task):
        raise RuntimeError("model unavailable")

    worker = FakeWorker(store, executor=fail)

    assert worker.run_once() is True
    failed = service.get_task("session-1", task.task_id)
    assert failed.state is TaskState.FAILED
    assert failed.result == {
        "error_code": "EXECUTION_FAILED",
        "message": "任务执行失败，请查看服务端日志。",
    }
    assert service.list_events("session-1", task.task_id)[-1].type == (
        "task_failed"
    )
    store.close()


def test_fake_worker_discards_result_after_cancellation_request(tmp_path):
    """A non-interruptible result is discarded after cancellation."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    service = TaskService(store)
    task = service.create_task(CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="描述这张遥感影像",
        asset_roles=(("asset-1", "image"),),
        client_request_id="client-request-1",
    ))
    service.queue_task("session-1", task.task_id)

    def finish_after_cancel(running_task):
        cancellation = service.cancel_task(
            running_task.session_id,
            running_task.task_id,
        )
        assert cancellation.state is TaskState.CANCEL_REQUESTED
        return {"response": "当前调用已完成", "mock": True}

    worker = FakeWorker(store, executor=finish_after_cancel)

    assert worker.run_once() is True
    completed = service.get_task("session-1", task.task_id)
    assert completed.state is TaskState.CANCELLED
    assert completed.result["error_code"] == "CANCELLED_BY_USER"
    assert [event.type for event in service.list_events(
        "session-1",
        task.task_id,
    )][-2:] == ["cancellation_requested", "task_cancelled"]
    store.close()


def test_fake_worker_cancellation_wins_over_late_failure(tmp_path):
    """A late executor failure cannot override requested cancellation."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    service = TaskService(store)
    task = service.create_task(CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="描述这张遥感影像",
        asset_roles=(("asset-1", "image"),),
        client_request_id="client-request-1",
    ))
    service.queue_task("session-1", task.task_id)

    def fail_after_cancel(running_task):
        service.cancel_task(running_task.session_id, running_task.task_id)
        raise RuntimeError("internal model path must not leak")

    worker = FakeWorker(store, executor=fail_after_cancel)

    assert worker.run_once() is True
    failed = service.get_task("session-1", task.task_id)
    assert failed.state is TaskState.CANCELLED
    assert failed.result["error_code"] == "CANCELLED_BY_USER"
    store.close()
