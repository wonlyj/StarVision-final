"""FastAPI application factory for the StarVision control plane."""

from __future__ import annotations

import asyncio
import shutil
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable, Dict, Mapping
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import (
    Cookie,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.api.schemas import (
    AssetReference,
    AssetResponse,
    ArtifactResponse,
    ConversationListResponse,
    ConversationResponse,
    CreateConversationRequest,
    DirectModuleExecutionRequest,
    CreateMessageRequest,
    CreateSessionRequest,
    ModuleCapabilityResponse,
    ModuleCatalogResponse,
    MessageListResponse,
    MessageResponse,
    PersistedAssetReference,
    SessionResponse,
    RetryTaskRequest,
    TaskAcceptedResponse,
    TaskListResponse,
    TaskSnapshotResponse,
)
from backend.application.resource_services import (
    SESSION_COOKIE_NAME,
    AssetService,
    ArtifactService,
    ConversationService,
    SessionService,
)
from backend.application.task_service import CreateTaskCommand, TaskService
from backend.config import BackendSettings
from backend.domain.errors import (
    AssetNotFound,
    AssetInUse,
    ArtifactNotFound,
    ConversationNotFound,
    IdempotencyConflict,
    InvalidModuleRequest,
    InvalidCursor,
    InvalidTaskState,
    PayloadTooLarge,
    QueueFull,
    RateLimited,
    SessionNotFound,
    SessionRequired,
    TaskNotFound,
    UnsupportedMediaType,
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
)
from backend.domain.module_catalog import (
    MODULE_CATALOG,
    get_capability,
    validate_direct_request,
)
from backend.infrastructure.sqlite_store import SQLiteStore


_REQUEST_ID: ContextVar[str | None] = ContextVar(
    "starvision_request_id",
    default=None,
)


def create_app(
    database_path: Path,
    settings: BackendSettings | None = None,
    frontend_dist: Path | None = None,
) -> FastAPI:
    """Create an API process that owns no CUDA or model objects."""
    database_path = Path(database_path).resolve()
    effective_settings = settings or BackendSettings(
        data_root=database_path.parent,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Open and close process-local backend infrastructure."""
        store = SQLiteStore(database_path)
        store.initialize()
        app.state.settings = effective_settings
        app.state.store = store
        app.state.task_service = TaskService(
            store,
            max_pending_tasks=effective_settings.max_pending_tasks,
            max_pending_tasks_per_session=(
                effective_settings.max_pending_tasks_per_session
            ),
            max_submissions_per_minute=(
                effective_settings.max_submissions_per_minute
            ),
        )
        app.state.session_service = SessionService(
            store,
            lifetime_hours=effective_settings.session_lifetime_hours,
        )
        app.state.conversation_service = ConversationService(store)
        app.state.asset_service = AssetService(
            store,
            effective_settings.storage_root,
            max_upload_bytes=effective_settings.max_upload_bytes,
            max_image_pixels=effective_settings.max_image_pixels,
        )
        app.state.artifact_service = ArtifactService(
            store,
            effective_settings.storage_root,
        )
        try:
            yield
        finally:
            store.close()

    app = FastAPI(
        title="StarVision Backend API",
        version="1.0.0",
        openapi_url="/api/v1/openapi.json",
        lifespan=lifespan,
    )
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list(effective_settings.allowed_hosts),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(effective_settings.allowed_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=[
            "Accept",
            "Content-Type",
            "Last-Event-ID",
            "X-Request-ID",
            "X-Session-ID",
        ],
        expose_headers=["Location", "Retry-After", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_boundary(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Enforce Origin policy and attach one stable request ID."""
        supplied = request.headers.get("X-Request-ID", "").strip()
        request_id = supplied[:128] if supplied else f"req_{uuid4().hex}"
        token = _REQUEST_ID.set(request_id)
        request.state.request_id = request_id
        try:
            origin = request.headers.get("Origin")
            mutating = request.method in {"POST", "PUT", "PATCH", "DELETE"}
            cookie_authenticated = SESSION_COOKIE_NAME in request.cookies
            if mutating and cookie_authenticated and not origin:
                response = _error_response(
                    403,
                    "ORIGIN_REQUIRED",
                    "Cookie 写请求必须携带有效 Origin。",
                    False,
                )
                response.headers["X-Request-ID"] = request_id
                return response
            if origin and mutating:
                allowed = set(effective_settings.allowed_origins)
                if not allowed:
                    parsed = urlsplit(origin)
                    allowed = {f"{request.url.scheme}://{request.headers.get('host')}"}
                    normalized_origin = f"{parsed.scheme}://{parsed.netloc}"
                else:
                    normalized_origin = origin.rstrip("/")
                if normalized_origin not in allowed:
                    response = _error_response(
                        403,
                        "ORIGIN_FORBIDDEN",
                        "请求来源不在允许列表中。",
                        False,
                    )
                    response.headers["X-Request-ID"] = request_id
                    return response
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            _REQUEST_ID.reset(token)

    _register_error_handlers(app)

    @app.get("/api/v1/health/live")
    def liveness() -> Dict[str, str]:
        """Report API process liveness without touching model runtime."""
        return {"status": "ok"}

    @app.get("/api/v1/health/ready")
    def readiness(request: Request) -> JSONResponse:
        """Report control-plane readiness without triggering model work."""
        store: SQLiteStore = request.app.state.store
        database_ready = store.is_ready()
        storage_root = request.app.state.asset_service.storage_root
        storage_ready, storage_free_bytes = _storage_health(storage_root)
        storage_capacity_ready = (
            storage_free_bytes >= effective_settings.min_free_storage_bytes
        )
        heartbeat = store.latest_worker_heartbeat()
        worker_ready = False
        registry_ready = False
        artifact_paths_ready = False
        if heartbeat is not None:
            age = (
                datetime.now(timezone.utc)
                - datetime.fromisoformat(heartbeat.last_seen_at)
            ).total_seconds()
            worker_ready = (
                age <= effective_settings.worker_freshness_seconds
                and heartbeat.status not in {"error", "stopping"}
                and heartbeat.runtime_mode == "real"
            )
            registry_ready = set(heartbeat.registry) == set(MODULE_CATALOG)
            artifact_paths_ready = (
                heartbeat.runtime_mode == "real"
                and heartbeat.artifact_paths_verified
            )
        ready = all((
            database_ready,
            storage_ready,
            storage_capacity_ready,
            worker_ready,
            registry_ready,
            artifact_paths_ready,
        ))
        return JSONResponse(
            status_code=(
                status.HTTP_200_OK
                if ready
                else status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            content={
                "status": "ready" if ready else "not_ready",
                "checks": {
                    "database": "ready" if database_ready else "not_ready",
                    "storage": "ready" if storage_ready else "not_ready",
                    "storage_capacity": (
                        "ready" if storage_capacity_ready else "not_ready"
                    ),
                    "worker": "ready" if worker_ready else "not_ready",
                    "module_registry": (
                        "ready" if registry_ready else "not_ready"
                    ),
                    "deployment_artifacts": (
                        "ready" if artifact_paths_ready else "not_ready"
                    ),
                },
            },
        )

    @app.post(
        "/api/v1/sessions",
        response_model=SessionResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_session(
        body: CreateSessionRequest,
        response: Response,
        request: Request,
    ) -> SessionResponse:
        """Create an opaque browser Session and set its HttpOnly cookie."""
        created = request.app.state.session_service.create(body.locale)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=created.token,
            httponly=True,
            samesite="lax",
            secure=effective_settings.cookie_secure,
            path="/",
        )
        return _session_response(created.snapshot)

    @app.get(
        "/api/v1/sessions/current",
        response_model=SessionResponse,
    )
    def current_session(
        request: Request,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> SessionResponse:
        """Return metadata for the authenticated Session."""
        return _session_response(
            _resolve_session(request, session_id, session_token)
        )

    @app.delete(
        "/api/v1/sessions/current",
        status_code=status.HTTP_204_NO_CONTENT,
    )
    def delete_current_session(
        request: Request,
        response: Response,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> Response:
        """Revoke the Session and request cancellation of active tasks."""
        resolved = _resolve_session(request, session_id, session_token)
        request.app.state.session_service.revoke(resolved.session_id)
        response.delete_cookie(SESSION_COOKIE_NAME, path="/")
        response.status_code = status.HTTP_204_NO_CONTENT
        return response

    @app.post(
        "/api/v1/conversations",
        response_model=ConversationResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_conversation(
        body: CreateConversationRequest,
        request: Request,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> ConversationResponse:
        """Create a Session-owned conversation."""
        resolved = _resolve_session(request, session_id, session_token)
        conversation = request.app.state.conversation_service.create(
            resolved.session_id,
            body.title,
        )
        return _conversation_response(conversation)

    @app.get(
        "/api/v1/conversations",
        response_model=ConversationListResponse,
    )
    def list_conversations(
        request: Request,
        limit: int = 20,
        cursor: str | None = None,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> ConversationListResponse:
        """List the latest conversations owned by the Session."""
        resolved = _resolve_session(request, session_id, session_token)
        items, next_cursor = request.app.state.conversation_service.list(
            resolved.session_id,
            max(1, min(limit, 100)),
            cursor,
        )
        return ConversationListResponse(
            items=[_conversation_response(item) for item in items],
            next_cursor=next_cursor,
            has_more=next_cursor is not None,
        )

    @app.get(
        "/api/v1/conversations/{conversation_id}",
        response_model=ConversationResponse,
    )
    def get_conversation(
        conversation_id: str,
        request: Request,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> ConversationResponse:
        """Return one Session-owned conversation."""
        resolved = _resolve_session(request, session_id, session_token)
        conversation = request.app.state.conversation_service.get(
            resolved.session_id,
            conversation_id,
        )
        return _conversation_response(conversation)

    @app.delete(
        "/api/v1/conversations/{conversation_id}",
        status_code=status.HTTP_204_NO_CONTENT,
    )
    def delete_conversation(
        conversation_id: str,
        request: Request,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> Response:
        """Soft-delete one Session-owned conversation."""
        resolved = _resolve_session(request, session_id, session_token)
        request.app.state.conversation_service.delete(
            resolved.session_id,
            conversation_id,
        )
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.get(
        "/api/v1/conversations/{conversation_id}/messages",
        response_model=MessageListResponse,
    )
    def list_messages(
        conversation_id: str,
        request: Request,
        limit: int = 50,
        cursor: str | None = None,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> MessageListResponse:
        """List persisted messages in an owned conversation."""
        resolved = _resolve_session(request, session_id, session_token)
        items, next_cursor = request.app.state.conversation_service.list_messages(
            resolved.session_id,
            conversation_id,
            max(1, min(limit, 100)),
            cursor,
        )
        original_filenames = request.app.state.store.get_asset_original_filenames(
            resolved.session_id,
            tuple(
                asset_id
                for item in items
                for asset_id, _role in item.asset_roles
            ),
        )
        return MessageListResponse(
            items=[
                _message_response(item, original_filenames)
                for item in items
            ],
            next_cursor=next_cursor,
            has_more=next_cursor is not None,
        )

    @app.post(
        "/api/v1/assets",
        response_model=AssetResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def upload_asset(
        request: Request,
        file: UploadFile = File(...),
        purpose: str = Form("inference"),
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> AssetResponse:
        """Upload and validate one Session-owned image asset."""
        if purpose != "inference":
            raise UnsupportedMediaType(purpose)
        resolved = _resolve_session(request, session_id, session_token)
        asset = request.app.state.asset_service.create(
            resolved.session_id,
            file.filename or "upload",
            file.content_type or "",
            file.file,
        )
        return _asset_response(asset)

    @app.get(
        "/api/v1/assets/{asset_id}",
        response_model=AssetResponse,
    )
    def get_asset(
        asset_id: str,
        request: Request,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> AssetResponse:
        """Return browser-safe metadata for an owned asset."""
        resolved = _resolve_session(request, session_id, session_token)
        asset = request.app.state.asset_service.get(
            resolved.session_id,
            asset_id,
        )
        return _asset_response(asset)

    @app.delete(
        "/api/v1/assets/{asset_id}",
        status_code=status.HTTP_204_NO_CONTENT,
    )
    def delete_asset(
        asset_id: str,
        request: Request,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> Response:
        """Soft-delete an unreferenced owned asset."""
        resolved = _resolve_session(request, session_id, session_token)
        request.app.state.asset_service.delete(resolved.session_id, asset_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.get("/api/v1/assets/{asset_id}/preview")
    def get_asset_preview(
        asset_id: str,
        request: Request,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> FileResponse:
        """Download the generated safe JPEG preview for an asset."""
        resolved = _resolve_session(request, session_id, session_token)
        asset_service: AssetService = request.app.state.asset_service
        path = asset_service.resolve_preview(resolved.session_id, asset_id)
        return FileResponse(path, media_type="image/jpeg")

    @app.get(
        "/api/v1/artifacts/{artifact_id}",
        response_model=ArtifactResponse,
    )
    def get_artifact(
        artifact_id: str,
        request: Request,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> ArtifactResponse:
        """Return browser-safe metadata for an owned artifact."""
        resolved = _resolve_session(request, session_id, session_token)
        artifact = request.app.state.artifact_service.get(
            resolved.session_id,
            artifact_id,
        )
        return _artifact_response(artifact)

    @app.get("/api/v1/artifacts/{artifact_id}/content")
    def get_artifact_content(
        artifact_id: str,
        request: Request,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> FileResponse:
        """Download authorized generated artifact content."""
        resolved = _resolve_session(request, session_id, session_token)
        service: ArtifactService = request.app.state.artifact_service
        artifact = service.get(resolved.session_id, artifact_id)
        path = service.resolve_path(resolved.session_id, artifact_id)
        return FileResponse(
            path,
            media_type=artifact.media_type,
            filename=f"{artifact.artifact_id}.png",
            headers={"ETag": f'"{artifact.sha256}"'},
        )

    @app.get(
        "/api/v1/modules",
        response_model=ModuleCatalogResponse,
    )
    def list_modules(request: Request) -> ModuleCatalogResponse:
        """List all capabilities without importing model code."""
        heartbeat = request.app.state.store.latest_worker_heartbeat()
        return ModuleCatalogResponse(items=[
            ModuleCapabilityResponse(**capability.to_public_dict(
                _module_runtime_state(
                    capability.name,
                    heartbeat,
                    effective_settings.worker_freshness_seconds,
                )
            ))
            for capability in MODULE_CATALOG.values()
        ])

    @app.get(
        "/api/v1/modules/{module_name}",
        response_model=ModuleCapabilityResponse,
    )
    def get_module(
        module_name: str,
        request: Request,
    ) -> ModuleCapabilityResponse | JSONResponse:
        """Return one fixed module capability without loading a model."""
        capability = get_capability(module_name)
        if capability is None:
            return _error_response(
                status.HTTP_404_NOT_FOUND,
                "MODULE_NOT_FOUND",
                "请求的功能模块不存在。",
                False,
            )
        heartbeat = request.app.state.store.latest_worker_heartbeat()
        return ModuleCapabilityResponse(**capability.to_public_dict(
            _module_runtime_state(
                module_name,
                heartbeat,
                effective_settings.worker_freshness_seconds,
            )
        ))

    @app.post(
        "/api/v1/modules/{module_name}/executions",
        response_model=TaskAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def execute_module(
        module_name: str,
        body: DirectModuleExecutionRequest,
        request: Request,
        response: Response,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> TaskAcceptedResponse | JSONResponse:
        """Validate and queue one explicit module execution."""
        capability = get_capability(module_name)
        if capability is None:
            return _error_response(
                404,
                "MODULE_NOT_FOUND",
                "请求的功能模块不存在。",
                False,
            )
        resolved = _resolve_session(request, session_id, session_token)
        asset_roles = tuple(
            (asset.asset_id, asset.role) for asset in body.assets
        )
        parameters = validate_direct_request(
            capability,
            asset_roles,
            body.parameters,
        )
        request.app.state.store.assert_assets_owned(
            resolved.session_id,
            tuple(asset_id for asset_id, _role in asset_roles),
        )
        service = _task_service(request)
        replayed = service.find_module_replay(
            resolved.session_id,
            body.client_request_id,
            module_name,
            asset_roles,
            parameters,
            body.conversation_id,
        )
        if replayed is not None:
            if replayed.state is TaskState.ACCEPTED:
                replayed = service.queue_task(
                    resolved.session_id,
                    replayed.task_id,
                )
            return _accepted_response(replayed, response)
        if body.conversation_id:
            conversation = request.app.state.conversation_service.get(
                resolved.session_id,
                body.conversation_id,
            )
        else:
            conversation = (
                request.app.state.conversation_service.get_or_create_for_request(
                    resolved.session_id,
                    body.client_request_id,
                    f"{capability.display_name}工具调用",
                )
            )
        task = service.create_task(CreateTaskCommand(
            session_id=resolved.session_id,
            conversation_id=conversation.conversation_id,
            content=body.content.strip() if body.content else f"module:{module_name}",
            asset_roles=asset_roles,
            client_request_id=body.client_request_id,
            source="module_execution",
            requested_module=module_name,
            parameters=parameters,
        ))
        queued = service.queue_task(
            resolved.session_id,
            task.task_id,
        )
        return _accepted_response(queued, response)

    @app.post(
        "/api/v1/conversations/{conversation_id}/messages",
        response_model=TaskAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def create_message(
        conversation_id: str,
        body: CreateMessageRequest,
        request: Request,
        response: Response,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> TaskAcceptedResponse:
        """Persist a user message and queue its orchestrated task."""
        resolved = _resolve_session(request, session_id, session_token)
        request.app.state.conversation_service.get(
            resolved.session_id,
            conversation_id,
        )
        request.app.state.store.assert_assets_owned(
            resolved.session_id,
            tuple(asset.asset_id for asset in body.assets),
        )
        service = _task_service(request)
        task = service.create_task(CreateTaskCommand(
            session_id=resolved.session_id,
            conversation_id=conversation_id,
            content=body.content,
            asset_roles=tuple(
                (asset.asset_id, asset.role) for asset in body.assets
            ),
            client_request_id=body.client_request_id,
            parameters={"response_language": body.response_language},
            persist_user_message=True,
        ))
        queued = service.queue_task(resolved.session_id, task.task_id)
        return _accepted_response(queued, response)

    @app.get(
        "/api/v1/tasks",
        response_model=TaskListResponse,
    )
    def list_tasks(
        request: Request,
        limit: int = Query(default=20, ge=1, le=100),
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> TaskListResponse:
        """Return the newest tasks owned by the authenticated Session."""
        resolved = _resolve_session(request, session_id, session_token)
        tasks = _task_service(request).list_tasks(
            resolved.session_id,
            limit,
        )
        original_filenames = request.app.state.store.get_asset_original_filenames(
            resolved.session_id,
            tuple(
                asset_id
                for task in tasks
                for asset_id, _role in task.asset_roles
            ),
        )
        return TaskListResponse(items=[
            _snapshot_response(
                task,
                original_filenames=original_filenames,
            )
            for task in tasks
        ])

    @app.get(
        "/api/v1/tasks/{task_id}",
        response_model=TaskSnapshotResponse,
    )
    def get_task(
        task_id: str,
        request: Request,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> TaskSnapshotResponse:
        """Return the authoritative task and public step snapshot."""
        resolved = _resolve_session(request, session_id, session_token)
        task = _task_service(request).get_task(resolved.session_id, task_id)
        steps = request.app.state.store.list_task_steps(
            resolved.session_id,
            task_id,
        )
        original_filenames = request.app.state.store.get_asset_original_filenames(
            resolved.session_id,
            tuple(asset_id for asset_id, _role in task.asset_roles),
        )
        return _snapshot_response(
            task,
            steps,
            original_filenames=original_filenames,
        )

    @app.post(
        "/api/v1/tasks/{task_id}/cancel",
        response_model=TaskSnapshotResponse,
    )
    def cancel_task(
        task_id: str,
        request: Request,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> TaskSnapshotResponse:
        """Request task cancellation at the next safe boundary."""
        resolved = _resolve_session(request, session_id, session_token)
        task = _task_service(request).cancel_task(
            resolved.session_id,
            task_id,
        )
        original_filenames = request.app.state.store.get_asset_original_filenames(
            resolved.session_id,
            tuple(asset_id for asset_id, _role in task.asset_roles),
        )
        return _snapshot_response(
            task,
            original_filenames=original_filenames,
        )

    @app.post(
        "/api/v1/tasks/{task_id}/retry",
        response_model=TaskAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def retry_task(
        task_id: str,
        body: RetryTaskRequest,
        request: Request,
        response: Response,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    ) -> TaskAcceptedResponse:
        """Create an auditable full or failed-step retry task."""
        resolved = _resolve_session(request, session_id, session_token)
        retried = _task_service(request).retry_task(
            resolved.session_id,
            task_id,
            body.client_request_id,
            body.mode,
        )
        return _accepted_response(retried, response)

    @app.get(
        "/api/v1/tasks/{task_id}/events",
        response_class=EventSourceResponse,
    )
    async def task_events(
        task_id: str,
        request: Request,
        session_id: str | None = Header(default=None, alias="X-Session-ID"),
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
        last_event_id: int | None = Header(default=None, alias="Last-Event-ID"),
    ) -> AsyncIterator[ServerSentEvent]:
        """Replay and stream ordered task events from Last-Event-ID."""
        resolved = _resolve_session(request, session_id, session_token)
        service = _task_service(request)
        cursor = last_event_id or 0
        while True:
            events = service.list_events(
                resolved.session_id,
                task_id,
                cursor,
            )
            for event in events:
                cursor = event.event_id
                yield _server_sent_event(event)
            snapshot = service.get_task(resolved.session_id, task_id)
            if snapshot.state in TERMINAL_TASK_STATES:
                return
            if await request.is_disconnected():
                return
            await asyncio.sleep(0.25)

    @app.get("/api/v1/runtime")
    def runtime_summary(request: Request) -> Dict[str, object]:
        """Return a path-free operational snapshot for the status panel."""
        store: SQLiteStore = request.app.state.store
        heartbeat = store.latest_worker_heartbeat()
        storage_ready, storage_free_bytes = _storage_health(
            request.app.state.asset_service.storage_root
        )
        return {
            "version": app.version,
            "queue_depth": store.count_pending_tasks(),
            "storage": {
                "writable": storage_ready,
                "free_bytes": storage_free_bytes,
                "minimum_free_bytes": (
                    effective_settings.min_free_storage_bytes
                ),
            },
            "worker": (
                {
                    "worker_id": heartbeat.worker_id,
                    "status": heartbeat.status,
                    "last_seen_at": heartbeat.last_seen_at,
                    "current_task_id": heartbeat.current_task_id,
                    "loaded_module": heartbeat.loaded_module,
                    "code_identity": heartbeat.code_identity,
                    "runtime_mode": heartbeat.runtime_mode,
                    "verification": {
                        "registered": set(heartbeat.registry)
                        == set(MODULE_CATALOG),
                        "artifact_paths_verified": (
                            heartbeat.artifact_paths_verified
                        ),
                        "smoke_passed": False,
                        "last_real_acceptance": None,
                    },
                }
                if heartbeat is not None
                else None
            ),
            "modules": [
                {
                    "name": name,
                    "runtime_state": _module_runtime_state(
                        name,
                        heartbeat,
                        effective_settings.worker_freshness_seconds,
                    ),
                }
                for name in MODULE_CATALOG
            ],
        }

    _register_prebuilt_frontend(app, frontend_dist)
    return app


def _register_prebuilt_frontend(
    app: FastAPI,
    frontend_dist: Path | None,
) -> None:
    """Serve the prebuilt same-origin SPA without requiring Node at runtime."""
    dist = (
        Path(frontend_dist)
        if frontend_dist is not None
        else Path(__file__).resolve().parents[2] / "frontend" / "dist"
    ).resolve()
    index = dist / "index.html"
    if not index.is_file():
        return

    @app.get("/", include_in_schema=False)
    def frontend_index() -> FileResponse:
        return FileResponse(index)

    @app.get("/{frontend_path:path}", include_in_schema=False)
    def frontend_file(frontend_path: str) -> FileResponse:
        if (
            frontend_path == "api"
            or frontend_path.startswith("api/")
            or frontend_path == "openapi.json"
        ):
            raise HTTPException(status_code=404)
        candidate = (dist / frontend_path).resolve()
        if candidate.is_relative_to(dist) and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(index)


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(TaskNotFound)
    async def task_not_found_handler(
        _request: Request,
        _error: TaskNotFound,
    ) -> JSONResponse:
        """Map hidden task lookup failure to stable JSON."""
        return _error_response(404, "TASK_NOT_FOUND", "任务不存在或不属于当前会话。", False)

    @app.exception_handler(IdempotencyConflict)
    async def idempotency_conflict_handler(
        _request: Request,
        _error: IdempotencyConflict,
    ) -> JSONResponse:
        """Map idempotency-key reuse to stable JSON."""
        return _error_response(409, "IDEMPOTENCY_KEY_REUSED", "同一 client_request_id 不能用于不同请求。", False)

    @app.exception_handler(SessionRequired)
    @app.exception_handler(SessionNotFound)
    async def session_required_handler(
        _request: Request,
        _error: Exception,
    ) -> JSONResponse:
        """Map absent, expired, or revoked Session to stable JSON."""
        return _error_response(401, "SESSION_REQUIRED", "需要有效的 StarVision 会话。", False)

    @app.exception_handler(ConversationNotFound)
    async def conversation_not_found_handler(
        _request: Request,
        _error: ConversationNotFound,
    ) -> JSONResponse:
        """Map hidden conversation lookup failure to stable JSON."""
        return _error_response(404, "CONVERSATION_NOT_FOUND", "会话不存在或不属于当前 Session。", False)

    @app.exception_handler(AssetNotFound)
    async def asset_not_found_handler(
        _request: Request,
        _error: AssetNotFound,
    ) -> JSONResponse:
        """Map hidden asset lookup failure to stable JSON."""
        return _error_response(404, "ASSET_NOT_FOUND", "资产不存在或不属于当前 Session。", False)

    @app.exception_handler(ArtifactNotFound)
    async def artifact_not_found_handler(
        _request: Request,
        _error: ArtifactNotFound,
    ) -> JSONResponse:
        """Map hidden artifact lookup failure to stable JSON."""
        return _error_response(404, "ARTIFACT_NOT_FOUND", "产物不存在或不属于当前 Session。", False)

    @app.exception_handler(AssetInUse)
    async def asset_in_use_handler(
        _request: Request,
        _error: AssetInUse,
    ) -> JSONResponse:
        """Map active asset references to a retryable conflict."""
        return _error_response(409, "ASSET_IN_USE", "资产仍被非终态任务引用。", True)

    @app.exception_handler(UnsupportedMediaType)
    async def unsupported_media_handler(
        _request: Request,
        _error: UnsupportedMediaType,
    ) -> JSONResponse:
        """Map image decode or format rejection to stable JSON."""
        return _error_response(415, "UNSUPPORTED_MEDIA_TYPE", "上传内容不是受支持且可解码的图像。", False)

    @app.exception_handler(PayloadTooLarge)
    async def payload_too_large_handler(
        _request: Request,
        _error: PayloadTooLarge,
    ) -> JSONResponse:
        """Map configured upload limits to stable JSON."""
        return _error_response(413, "PAYLOAD_TOO_LARGE", "上传内容超过服务端限制。", False)

    @app.exception_handler(InvalidModuleRequest)
    async def invalid_module_request_handler(
        _request: Request,
        error: InvalidModuleRequest,
    ) -> JSONResponse:
        """Map explicit module contract violations to stable JSON."""
        return _error_response(400, error.code, str(error), False)

    @app.exception_handler(QueueFull)
    async def queue_full_handler(
        _request: Request,
        _error: QueueFull,
    ) -> JSONResponse:
        """Map bounded queue pressure to retryable stable JSON."""
        response = _error_response(429, "QUEUE_FULL", "任务队列已满，请稍后重试。", True)
        response.headers["Retry-After"] = "3"
        return response

    @app.exception_handler(RateLimited)
    async def rate_limited_handler(
        _request: Request,
        _error: RateLimited,
    ) -> JSONResponse:
        """Map per-Session submission rate pressure to stable JSON."""
        response = _error_response(
            429,
            "RATE_LIMITED",
            "任务提交过于频繁，请稍后重试。",
            True,
        )
        response.headers["Retry-After"] = "60"
        return response

    @app.exception_handler(InvalidCursor)
    async def invalid_cursor_handler(
        _request: Request,
        _error: InvalidCursor,
    ) -> JSONResponse:
        """Map malformed opaque cursors to stable JSON."""
        return _error_response(
            400,
            "INVALID_CURSOR",
            "分页游标无效。",
            False,
        )

    @app.exception_handler(InvalidTaskState)
    async def invalid_task_state_handler(
        _request: Request,
        _error: InvalidTaskState,
    ) -> JSONResponse:
        """Map invalid retry state to stable JSON."""
        return _error_response(409, "TASK_NOT_RETRYABLE", "当前任务状态不能重试。", False)


def _resolve_session(
    request: Request,
    explicit_session_id: str | None,
    session_token: str | None,
) -> SessionSnapshot:
    service: SessionService = request.app.state.session_service
    if explicit_session_id:
        if not request.app.state.settings.allow_development_session_header:
            raise SessionRequired()
        return service.ensure_development_session(explicit_session_id)
    if session_token:
        return service.resolve_token(session_token)
    raise SessionRequired()


def _task_service(request: Request) -> TaskService:
    return request.app.state.task_service


def _storage_health(storage_root: Path) -> tuple[bool, int]:
    """Probe controlled storage writability and free bytes without paths."""
    probe = storage_root / f".health-{uuid4().hex}.tmp"
    writable = False
    try:
        with probe.open("xb") as target:
            target.write(b"")
        writable = True
    except OSError:
        writable = False
    finally:
        probe.unlink(missing_ok=True)
    try:
        free_bytes = shutil.disk_usage(storage_root).free
    except OSError:
        free_bytes = 0
    return writable, free_bytes


def _module_runtime_state(
    module_name: str,
    heartbeat,
    worker_freshness_seconds: int,
) -> str:
    if heartbeat is None or module_name not in heartbeat.registry:
        return "unloaded"
    try:
        age = (
            datetime.now(timezone.utc)
            - datetime.fromisoformat(heartbeat.last_seen_at)
        ).total_seconds()
    except (TypeError, ValueError):
        return "unloaded"
    if (
        age > worker_freshness_seconds
        or heartbeat.status in {"error", "stopping"}
        or heartbeat.runtime_mode != "real"
    ):
        return "unloaded"
    if heartbeat.loaded_module == module_name:
        return "busy" if heartbeat.status == "busy" else "ready"
    return "unloaded"


def _session_response(snapshot: SessionSnapshot) -> SessionResponse:
    return SessionResponse(
        session_id=snapshot.session_id,
        locale=snapshot.locale,
        created_at=snapshot.created_at,
        expires_at=snapshot.expires_at,
    )


def _conversation_response(
    snapshot: ConversationSnapshot,
) -> ConversationResponse:
    return ConversationResponse(
        conversation_id=snapshot.conversation_id,
        title=snapshot.title,
        created_at=snapshot.created_at,
        updated_at=snapshot.updated_at,
    )


def _message_response(
    snapshot: MessageSnapshot,
    original_filenames: Mapping[str, str],
) -> MessageResponse:
    return MessageResponse(
        message_id=snapshot.message_id,
        role=snapshot.role,
        content=snapshot.content,
        assets=[
            PersistedAssetReference(
                asset_id=asset_id,
                role=role,
                original_filename=original_filenames[asset_id],
            )
            for asset_id, role in snapshot.asset_roles
        ],
        task_id=snapshot.task_id,
        created_at=snapshot.created_at,
    )


def _asset_response(snapshot: AssetSnapshot) -> AssetResponse:
    return AssetResponse(
        asset_id=snapshot.asset_id,
        status=snapshot.status,
        original_filename=snapshot.original_filename,
        media_type=snapshot.media_type,
        size_bytes=snapshot.size_bytes,
        sha256=snapshot.sha256,
        width=snapshot.width,
        height=snapshot.height,
        bands=snapshot.bands,
        preview_url=f"/api/v1/assets/{snapshot.asset_id}/preview",
        created_at=snapshot.created_at,
    )


def _artifact_response(snapshot: ArtifactSnapshot) -> ArtifactResponse:
    return ArtifactResponse(
        artifact_id=snapshot.artifact_id,
        task_id=snapshot.task_id,
        step_id=snapshot.step_id,
        kind=snapshot.kind,
        media_type=snapshot.media_type,
        size_bytes=snapshot.size_bytes,
        sha256=snapshot.sha256,
        width=snapshot.width,
        height=snapshot.height,
        download_url=f"/api/v1/artifacts/{snapshot.artifact_id}/content",
        created_at=snapshot.created_at,
    )


def _snapshot_response(
    snapshot: TaskSnapshot,
    steps=(),
    *,
    original_filenames: Mapping[str, str],
) -> TaskSnapshotResponse:
    return TaskSnapshotResponse(
        task_id=snapshot.task_id,
        conversation_id=snapshot.conversation_id,
        content=snapshot.content,
        assets=[
            PersistedAssetReference(
                asset_id=asset_id,
                role=role,
                original_filename=original_filenames[asset_id],
            )
            for asset_id, role in snapshot.asset_roles
        ],
        state=snapshot.state.value,
        stage=snapshot.stage,
        cancel_requested=snapshot.cancel_requested,
        created_at=snapshot.created_at,
        updated_at=snapshot.updated_at,
        result=snapshot.result,
        source=snapshot.source,
        requested_module=snapshot.requested_module,
        parameters=snapshot.parameters or {},
        retry_of_task_id=snapshot.retry_of_task_id,
        retry_mode=snapshot.retry_mode,
        plan=[
            {
                "step_id": step.step_id,
                "module_name": step.module_name,
                "state": step.state,
                "depends_on": list(step.depends_on),
                "error_code": step.error_code,
            }
            for step in steps
        ],
    )


def _accepted_response(
    snapshot: TaskSnapshot,
    response: Response,
) -> TaskAcceptedResponse:
    base = f"/api/v1/tasks/{snapshot.task_id}"
    response.headers["Location"] = base
    return TaskAcceptedResponse(
        task_id=snapshot.task_id,
        state=snapshot.state.value,
        snapshot_url=base,
        events_url=f"{base}/events",
        cancel_url=f"{base}/cancel",
        submitted_at=snapshot.created_at,
    )


def _server_sent_event(event: TaskEvent) -> ServerSentEvent:
    data = {
        "schema_version": 1,
        "event_id": event.event_id,
        "task_id": event.task_id,
        "type": event.type,
        "timestamp": event.timestamp,
        **event.data,
    }
    return ServerSentEvent(
        data=data,
        event=event.type,
        id=str(event.event_id),
        retry=3000,
    )


def _error_response(
    status_code: int,
    code: str,
    message: str,
    recoverable: bool,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "recoverable": recoverable,
                "retryable": recoverable,
                "request_id": _REQUEST_ID.get(),
            }
        },
    )
