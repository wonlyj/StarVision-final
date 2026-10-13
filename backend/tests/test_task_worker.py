"""End-to-end Worker tests through the TaskExecutor seam."""

from __future__ import annotations

import base64
import inspect
import sqlite3
from io import BytesIO
from types import SimpleNamespace

import pytest

from backend.application.resource_services import (
    AssetService,
    ArtifactService,
    ConversationService,
    SessionService,
)
from backend.application.task_service import CreateTaskCommand, TaskService
from backend.domain.execution import ExecutionOutcome, ExecutionRequest
from backend.domain.models import TaskState
from backend.domain.module_catalog import MODULE_CATALOG
from backend.infrastructure.sqlite_store import SQLiteStore
from backend.worker.fake_executor import FakeTaskExecutor
from backend.worker.execution_support import StoreExecutionObserver
from backend.worker.real_executor import StarVisionAgentExecutor
from backend.worker.result_adapter import ResultAdapter
from backend.worker.task_worker import TaskWorker, _WorkerExecutionObserver
from orchestrator.src.execution import ExecutionStep, TaskPlan


PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB"
    "AScY42YAAAAASUVORK5CYII="
)


class RetainingExecutor:
    """Small executor that exposes a genuinely retained module to Worker."""

    registry_names = tuple(MODULE_CATALOG)

    def __init__(self, store: SQLiteStore) -> None:
        self.store = store
        self.loaded_module_names: tuple[str, ...] = ()
        self.heartbeat_during_step = None
        self.heartbeat_after_step = None

    def execute(self, request: ExecutionRequest, observer, cancellation) -> ExecutionOutcome:
        plan = TaskPlan(
            tool_name="image_captioning",
            inputs={},
            task_id="step-heartbeat",
            label="image_captioning",
        )
        observer.on_plan_created([plan])
        observer.on_step_started(plan)
        self.heartbeat_during_step = self.store.latest_worker_heartbeat()
        self.loaded_module_names = ("image_captioning",)
        observer.on_step_finished(ExecutionStep(
            plan=plan,
            status="success",
            result={"status": "success", "module": "image_captioning"},
        ))
        self.heartbeat_after_step = self.store.latest_worker_heartbeat()
        return ExecutionOutcome(response="done")


class ReleasingExecutor(RetainingExecutor):
    """Executor exposing the optional post-task GPU release hook."""

    def __init__(self, store: SQLiteStore) -> None:
        super().__init__(store)
        self.release_calls = 0

    def release_task_resources(self) -> None:
        self.release_calls += 1
        self.loaded_module_names = ()


def test_worker_execution_observer_public_methods_have_docstrings():
    """Observer protocol methods document their externally visible behavior."""
    for method_name in (
        "on_plan_created",
        "on_step_started",
        "on_step_finished",
        "on_step_reused",
    ):
        assert inspect.getdoc(getattr(_WorkerExecutionObserver, method_name))


def test_logical_step_ids_are_isolated_between_task_snapshots(tmp_path):
    """Repeated MLLM step names remain local to their owning task."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    session = SessionService(store).create().snapshot
    conversation = ConversationService(store).create(session.session_id, "test")
    service = TaskService(store)
    tasks = [
        service.create_task(CreateTaskCommand(
            session_id=session.session_id,
            conversation_id=conversation.conversation_id,
            content=f"detect changes {index}",
            asset_roles=(),
            client_request_id=f"request-step-isolation-{index}",
        ))
        for index in range(2)
    ]
    plan = TaskPlan(
        tool_name="change_detection",
        inputs={},
        task_id="detect_changes",
        label="detect changes",
    )

    for task in tasks:
        observer = StoreExecutionObserver(store, task)
        observer.on_plan_created([plan])
        observer.on_step_started(plan)
        observer.on_step_finished(ExecutionStep(
            plan=plan,
            status="success",
            result={"status": "success", "module": "change_detection"},
        ))

    for task in tasks:
        steps = store.list_task_steps(session.session_id, task.task_id)
        assert [(step.task_id, step.step_id, step.state) for step in steps] == [
            (task.task_id, "detect_changes", "completed")
        ]
    store.close()


def test_legacy_step_identity_migration_backfills_each_task_from_events(
    tmp_path,
):
    """Existing runtime history recovers steps lost to the global legacy key."""
    database = tmp_path / "starvision.sqlite3"
    store = SQLiteStore(database)
    store.initialize()
    session = SessionService(store).create().snapshot
    conversation = ConversationService(store).create(session.session_id, "test")
    service = TaskService(store)
    tasks = [
        service.create_task(CreateTaskCommand(
            session_id=session.session_id,
            conversation_id=conversation.conversation_id,
            content=f"detect changes {index}",
            asset_roles=(),
            client_request_id=f"request-legacy-step-{index}",
        ))
        for index in range(2)
    ]
    plan = TaskPlan(
        tool_name="change_detection",
        inputs={},
        task_id="detect_changes",
        label="detect changes",
    )
    for task in tasks:
        observer = StoreExecutionObserver(store, task)
        observer.on_plan_created([plan])
        observer.on_step_started(plan)
        observer.on_step_finished(ExecutionStep(
            plan=plan,
            status="success",
            result={"status": "success", "module": "change_detection"},
        ))
    store.close()

    connection = sqlite3.connect(database)
    connection.execute("PRAGMA foreign_keys=OFF")
    connection.execute("ALTER TABLE task_steps RENAME TO task_steps_current")
    connection.execute("""
        CREATE TABLE task_steps (
            step_id TEXT PRIMARY KEY,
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
            finished_at TEXT
        )
    """)
    connection.execute("""
        INSERT INTO task_steps
        SELECT * FROM task_steps_current WHERE task_id = ?
    """, (tasks[0].task_id,))
    connection.execute("DROP TABLE task_steps_current")
    connection.commit()
    connection.close()

    migrated = SQLiteStore(database)
    migrated.initialize()

    assert [
        len(migrated.list_task_steps(session.session_id, task.task_id))
        for task in tasks
    ] == [1, 1]
    migrated.close()


def test_real_executor_reports_modules_retained_by_lazy_loader():
    """The Worker can query real loader state without triggering model load."""
    executor = StarVisionAgentExecutor(result_adapter=None)  # type: ignore[arg-type]

    assert executor.loaded_module_names == ()

    executor._agent = SimpleNamespace(
        loader=SimpleNamespace(loaded_modules={"visual_qa", "image_captioning"})
    )

    assert set(executor.loaded_module_names) == {
        "visual_qa",
        "image_captioning",
    }


def test_task_worker_heartbeat_tracks_active_and_retained_module(tmp_path):
    """Busy and idle heartbeats reflect observed execution and loader state."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    session = SessionService(store).create().snapshot
    conversation = ConversationService(store).create(session.session_id, "test")
    service = TaskService(store)
    task = service.create_task(CreateTaskCommand(
        session_id=session.session_id,
        conversation_id=conversation.conversation_id,
        content="module:image_captioning",
        asset_roles=(),
        client_request_id="request-heartbeat-module",
        source="module_execution",
        requested_module="image_captioning",
    ))
    service.queue_task(session.session_id, task.task_id)
    executor = RetainingExecutor(store)
    worker = TaskWorker(
        store,
        AssetService(store, tmp_path / "storage"),
        executor,
        heartbeat_seconds=0.01,
        runtime_mode="real",
        artifact_paths_verified=True,
    )

    assert worker.run_once() is True

    during = executor.heartbeat_during_step
    assert during is not None
    assert during.status == "busy"
    assert during.current_task_id == task.task_id
    assert during.current_step_id == "step-heartbeat"
    assert during.loaded_module == "image_captioning"
    after_step = executor.heartbeat_after_step
    assert after_step is not None
    assert after_step.status == "busy"
    assert after_step.current_task_id == task.task_id
    assert after_step.current_step_id is None
    assert after_step.loaded_module is None
    idle = store.latest_worker_heartbeat()
    assert idle is not None
    assert idle.status == "idle"
    assert idle.current_task_id is None
    assert idle.current_step_id is None
    assert idle.loaded_module == "image_captioning"
    store.close()


def test_task_worker_releases_optional_gpu_resources_before_idle_heartbeat(
    tmp_path,
):
    """Real executors can release task modules at the durable task boundary."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    session = SessionService(store).create().snapshot
    conversation = ConversationService(store).create(session.session_id, "test")
    service = TaskService(store)
    task = service.create_task(CreateTaskCommand(
        session_id=session.session_id,
        conversation_id=conversation.conversation_id,
        content="module:image_captioning",
        asset_roles=(),
        client_request_id="request-release-task-resources",
        source="module_execution",
        requested_module="image_captioning",
    ))
    service.queue_task(session.session_id, task.task_id)
    executor = ReleasingExecutor(store)
    worker = TaskWorker(
        store,
        AssetService(store, tmp_path / "storage"),
        executor,
    )

    assert worker.run_once() is True

    assert executor.release_calls == 1
    heartbeat = store.latest_worker_heartbeat()
    assert heartbeat is not None
    assert heartbeat.status == "idle"
    assert heartbeat.loaded_module is None
    store.close()


def test_task_worker_marks_stopping_without_claiming_active_work(tmp_path):
    """Shutdown heartbeat keeps retained-model truth but clears active work."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    executor = RetainingExecutor(store)
    executor.loaded_module_names = ("image_captioning",)
    worker = TaskWorker(
        store,
        AssetService(store, tmp_path / "storage"),
        executor,
        runtime_mode="real",
        artifact_paths_verified=True,
    )
    worker.current_step_id = "step-old"
    worker.active_module = "image_captioning"
    worker.last_active_module = "image_captioning"

    worker.mark_stopping()

    heartbeat = store.latest_worker_heartbeat()
    assert heartbeat is not None
    assert heartbeat.status == "stopping"
    assert heartbeat.current_task_id is None
    assert heartbeat.current_step_id is None
    assert heartbeat.loaded_module == "image_captioning"
    store.close()


@pytest.mark.parametrize("module_name", tuple(MODULE_CATALOG))
def test_fake_worker_executes_every_module_through_one_contract(
    tmp_path,
    module_name,
):
    """All eight tools share queue, step, result, and artifact behavior."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    session = SessionService(store).create().snapshot
    conversation = ConversationService(store).create(session.session_id, "test")
    asset_service = AssetService(store, tmp_path / "storage")
    first = asset_service.create(
        session.session_id,
        "first.png",
        "image/png",
        BytesIO(PNG_1X1),
    )
    second = asset_service.create(
        session.session_id,
        "second.png",
        "image/png",
        BytesIO(PNG_1X1),
    )
    capability = MODULE_CATALOG[module_name]
    role_assets = []
    for index, role in enumerate(capability.required_asset_roles):
        role_assets.append(((first, second)[min(index, 1)].asset_id, role))
    parameters = {
        "question": "图中是什么场景？",
        "referring_expression": "左侧船只",
        "object_type": "ship",
    }
    selected_parameters = {
        key: value
        for key, value in parameters.items()
        if key in capability.required_parameters
    }
    service = TaskService(store)
    task = service.create_task(CreateTaskCommand(
        session_id=session.session_id,
        conversation_id=conversation.conversation_id,
        content=f"module:{module_name}",
        asset_roles=tuple(role_assets),
        client_request_id=f"request-{module_name}",
        source="module_execution",
        requested_module=module_name,
        parameters=selected_parameters,
    ))
    service.queue_task(session.session_id, task.task_id)
    artifact_service = ArtifactService(store, tmp_path / "storage")
    worker = TaskWorker(
        store,
        asset_service,
        FakeTaskExecutor(ResultAdapter(artifact_service)),
        heartbeat_seconds=0.01,
    )

    assert worker.run_once() is True
    completed = service.get_task(session.session_id, task.task_id)

    assert completed.state is TaskState.COMPLETED
    assert completed.result["mock"] is True
    assert completed.result["results"][0]["module_name"] == module_name
    assert "base64" not in str(completed.result).lower()
    assert [step.state for step in store.list_task_steps(
        session.session_id,
        task.task_id,
    )] == ["completed"]
    event_types = [event.type for event in service.list_events(
        session.session_id,
        task.task_id,
    )]
    assert "plan_created" in event_types
    assert "step_completed" in event_types
    expected_artifact_kinds = {
        "change_detection": ["change_mask"],
        "semantic_segmentation": [
            "segmentation_mask",
            "segmentation_preview",
            "segmentation_overlay",
        ],
        "object_counting": ["counting_overlay"],
        "visual_grounding": ["grounding_overlay"],
    }
    if module_name in expected_artifact_kinds:
        artifacts = store.list_artifacts(session.session_id, task.task_id)
        assert [artifact.kind for artifact in artifacts] == (
            expected_artifact_kinds[module_name]
        )
        assert all(
            artifact_service.resolve_path(
                session.session_id,
                artifact.artifact_id,
            ).is_file()
            for artifact in artifacts
        )
    store.close()
