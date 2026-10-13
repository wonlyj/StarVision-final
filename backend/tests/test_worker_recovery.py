"""Worker heartbeat, lease, and recovery behavior."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier

from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.application.resource_services import AssetService, ArtifactService
from backend.application.task_service import CreateTaskCommand, TaskService
from backend.domain.models import TaskState, WorkerHeartbeat
from backend.domain.module_catalog import MODULE_CATALOG
from backend.infrastructure.sqlite_store import SQLiteStore
from backend.worker.fake_executor import FakeTaskExecutor
from backend.worker.result_adapter import ResultAdapter
from backend.worker.task_worker import TaskWorker


def test_expired_worker_lease_becomes_auditable_interrupted_task(tmp_path):
    """A crashed Worker cannot leave a task indefinitely running."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    service = TaskService(store)
    task = service.create_task(CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="描述影像",
        asset_roles=(),
        client_request_id="request-1",
    ))
    service.queue_task("session-1", task.task_id)
    started = datetime(2026, 8, 7, tzinfo=timezone.utc)

    claimed = store.claim_next_task(
        "worker-1",
        started.isoformat(),
        lease_seconds=5,
    )
    recovered = store.recover_expired_leases(
        (started + timedelta(seconds=6)).isoformat()
    )

    assert claimed is not None
    assert recovered == [task.task_id]
    interrupted = service.get_task("session-1", task.task_id)
    assert interrupted.state is TaskState.INTERRUPTED
    assert interrupted.result["error_code"] == "WORKER_LEASE_EXPIRED"
    assert service.list_events("session-1", task.task_id)[-1].type == (
        "task_interrupted"
    )
    retried = service.retry_task(
        "session-1",
        task.task_id,
        "retry-1",
        mode="full",
    )
    assert retried.state is TaskState.QUEUED
    assert retried.retry_of_task_id == task.task_id
    assert retried.retry_mode == "full"
    store.close()


def test_worker_can_renew_an_owned_running_lease(tmp_path):
    """Lease renewal extends the recovery deadline for the current owner."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    service = TaskService(store)
    task = service.create_task(CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="describe",
        asset_roles=(),
        client_request_id="renew-1",
    ))
    service.queue_task("session-1", task.task_id)
    started = datetime(2026, 8, 7, tzinfo=timezone.utc)
    assert store.claim_next_task(
        "worker-1",
        started.isoformat(),
        lease_seconds=5,
    ) is not None

    assert store.renew_lease(
        "worker-1",
        task.task_id,
        (started + timedelta(seconds=4)).isoformat(),
        lease_seconds=5,
    ) is True
    assert store.recover_expired_leases(
        (started + timedelta(seconds=6)).isoformat()
    ) == []
    store.close()


def test_readiness_requires_recent_worker_with_complete_registry(tmp_path):
    """API readiness turns green only after a real registry heartbeat exists."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        now = datetime.now(timezone.utc).isoformat()
        app.state.store.record_worker_heartbeat(WorkerHeartbeat(
            worker_id="worker-1",
            status="idle",
            last_seen_at=now,
            current_task_id=None,
            current_step_id=None,
            loaded_module=None,
            registry=tuple(MODULE_CATALOG),
            version="1.0.0",
            code_identity="test",
        ))

        response = client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["checks"]["worker"] == "ready"
    assert response.json()["checks"]["module_registry"] == "ready"
    assert response.json()["checks"]["deployment_artifacts"] == "ready"


def test_fake_worker_heartbeat_never_claims_production_readiness(tmp_path):
    """A complete fake registry is useful for UI tests but is not ready."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        app.state.store.record_worker_heartbeat(WorkerHeartbeat(
            worker_id="fake-worker-1",
            status="idle",
            last_seen_at=datetime.now(timezone.utc).isoformat(),
            current_task_id=None,
            current_step_id=None,
            loaded_module=None,
            registry=tuple(MODULE_CATALOG),
            version="1.0.0",
            code_identity="test",
            runtime_mode="fake",
        ))

        response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json()["checks"]["worker"] == "not_ready"
    assert response.json()["checks"]["module_registry"] == "ready"
    assert response.json()["checks"]["deployment_artifacts"] == "not_ready"


def test_two_workers_cannot_claim_the_same_queued_task(tmp_path):
    """The SQLite compare-and-swap claim stays unique across connections."""
    database = tmp_path / "starvision.sqlite3"
    first = SQLiteStore(database)
    second = SQLiteStore(database)
    first.initialize()
    second.initialize()
    service = TaskService(first)
    task = service.create_task(CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="描述影像",
        asset_roles=(),
        client_request_id="request-race-1",
    ))
    service.queue_task("session-1", task.task_id)
    barrier = Barrier(2)

    def claim(store, worker_id):
        barrier.wait(timeout=2)
        return store.claim_next_task(
            worker_id,
            datetime.now(timezone.utc).isoformat(),
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(
            lambda item: claim(*item),
            ((first, "worker-1"), (second, "worker-2")),
        ))

    assert sum(result is not None for result in results) == 1
    assert {result.task_id for result in results if result is not None} == {
        task.task_id
    }
    first.close()
    second.close()


def test_worker_marks_task_failed_at_soft_timeout_boundary(tmp_path):
    """A deadline reached before execution produces a stable timeout error."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    service = TaskService(store)
    task = service.create_task(CreateTaskCommand(
        session_id="session-1",
        conversation_id="conversation-1",
        content="describe",
        asset_roles=(),
        client_request_id="timeout-1",
    ))
    service.queue_task("session-1", task.task_id)
    storage = tmp_path / "storage"
    worker = TaskWorker(
        store,
        AssetService(store, storage),
        FakeTaskExecutor(ResultAdapter(ArtifactService(store, storage))),
        task_timeout_seconds=0,
        heartbeat_seconds=0.01,
    )

    assert worker.run_once() is True

    failed = service.get_task("session-1", task.task_id)
    assert failed.state is TaskState.FAILED
    assert failed.result["error_code"] == "TASK_TIMEOUT"
    store.close()
