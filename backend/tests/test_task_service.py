"""Behavior tests for the backend task application service."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from backend.application.task_service import CreateTaskCommand, TaskService
from backend.domain.errors import IdempotencyConflict, QueueFull, RateLimited
from backend.domain.models import TaskState
from backend.infrastructure.sqlite_store import SQLiteStore


@pytest.fixture()
def task_service(tmp_path):
    """Create a task service backed by a real temporary SQLite database."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    try:
        yield TaskService(store)
    finally:
        store.close()


def test_create_task_is_idempotent_and_emits_received_event(task_service):
    """A retried browser request resolves to the original accepted task."""
    command = CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="描述这张遥感影像",
        asset_roles=(
            ("asset-1", "image"),
        ),
        client_request_id="client-request-1",
    )

    created = task_service.create_task(command)
    repeated = task_service.create_task(command)

    assert repeated.task_id == created.task_id
    assert created.state is TaskState.ACCEPTED
    assert task_service.get_task("session-1", created.task_id) == created
    assert [event.type for event in task_service.list_events(
        "session-1",
        created.task_id,
    )] == ["task_received"]


def test_idempotency_key_cannot_be_reused_for_different_content(task_service):
    """The same client key cannot silently point at two logical requests."""
    first = CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="描述这张遥感影像",
        asset_roles=(("asset-1", "image"),),
        client_request_id="client-request-1",
    )
    conflicting = CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="统计其中的飞机数量",
        asset_roles=(("asset-1", "image"),),
        client_request_id="client-request-1",
    )
    task_service.create_task(first)

    with pytest.raises(IdempotencyConflict):
        task_service.create_task(conflicting)


def test_concurrent_retries_resolve_to_one_task(task_service, monkeypatch):
    """Concurrent retries cannot escape the database idempotency boundary."""
    command = CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="描述这张遥感影像",
        asset_roles=(("asset-1", "image"),),
        client_request_id="client-request-1",
    )
    original_find = task_service.store.find_by_idempotency_key
    callers_ready = Barrier(2)

    def synchronized_find(session_id, client_request_id):
        callers_ready.wait(timeout=2)
        return original_find(session_id, client_request_id)

    monkeypatch.setattr(
        task_service.store,
        "find_by_idempotency_key",
        synchronized_find,
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        created = list(executor.map(task_service.create_task, (command, command)))

    assert created[0].task_id == created[1].task_id
    assert [event.type for event in task_service.list_events(
        "session-1",
        created[0].task_id,
    )] == ["task_received"]


def test_cancel_accepted_task_is_idempotent(task_service):
    """Cancelling before worker claim reaches one stable terminal state."""
    task = task_service.create_task(CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="描述这张遥感影像",
        asset_roles=(("asset-1", "image"),),
        client_request_id="client-request-1",
    ))

    cancelled = task_service.cancel_task("session-1", task.task_id)
    repeated = task_service.cancel_task("session-1", task.task_id)

    assert cancelled.state is TaskState.CANCELLED
    assert repeated == cancelled
    assert [event.type for event in task_service.list_events(
        "session-1",
        task.task_id,
    )] == ["task_received", "task_cancelled"]


def test_session_pending_limit_is_enforced(task_service):
    """One Session cannot occupy more than its configured active slots."""
    limited = TaskService(
        task_service.store,
        max_pending_tasks=10,
        max_pending_tasks_per_session=1,
        max_submissions_per_minute=10,
    )
    limited.create_task(CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="first",
        asset_roles=(),
        client_request_id="request-1",
    ))

    with pytest.raises(QueueFull):
        limited.create_task(CreateTaskCommand(
            session_id="session-1",
            conversation_id="conversation-1",
            content="second",
            asset_roles=(),
            client_request_id="request-2",
        ))


def test_session_submission_rate_is_enforced(task_service):
    """Recent durable submissions enforce the per-minute rate boundary."""
    limited = TaskService(
        task_service.store,
        max_pending_tasks=10,
        max_pending_tasks_per_session=10,
        max_submissions_per_minute=1,
    )
    limited.create_task(CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="first",
        asset_roles=(),
        client_request_id="request-1",
    ))

    with pytest.raises(RateLimited):
        limited.create_task(CreateTaskCommand(
            session_id="session-1",
            conversation_id="conversation-1",
            content="second",
            asset_roles=(),
            client_request_id="request-2",
        ))


def test_concurrent_submissions_cannot_exceed_global_queue_limit(tmp_path):
    """Quota count and insert share one cross-connection write transaction."""
    database = tmp_path / "starvision.sqlite3"
    stores = (SQLiteStore(database), SQLiteStore(database))
    for store in stores:
        store.initialize()
    services = tuple(TaskService(
        store,
        max_pending_tasks=1,
        max_pending_tasks_per_session=10,
        max_submissions_per_minute=10,
    ) for store in stores)
    barrier = Barrier(2)
    for service in services:
        original = service.store.find_by_idempotency_key

        def synchronized_find(session_id, client_request_id, lookup=original):
            barrier.wait(timeout=2)
            return lookup(session_id, client_request_id)

        service.store.find_by_idempotency_key = synchronized_find

    commands = tuple(CreateTaskCommand(
        session_id=f"session-{index}",
        conversation_id=f"conversation-{index}",
        content="submit",
        asset_roles=(),
        client_request_id=f"request-{index}",
    ) for index in (1, 2))

    def submit(item):
        service, command = item
        try:
            return service.create_task(command)
        except QueueFull as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(submit, zip(services, commands)))

    assert sum(isinstance(result, QueueFull) for result in results) == 1
    assert sum(not isinstance(result, Exception) for result in results) == 1
    for store in stores:
        store.close()
