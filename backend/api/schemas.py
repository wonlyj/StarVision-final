"""Pydantic request and response contracts for API v1."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class AssetReference(BaseModel):
    """Reference one previously uploaded asset by its logical role."""

    asset_id: str = Field(min_length=1, max_length=128)
    role: Literal["image", "image_t1", "image_t2"]


class PersistedAssetReference(BaseModel):
    """Expose one stored asset reference with server-owned display metadata."""

    asset_id: str = Field(min_length=1, max_length=128)
    role: Literal["image", "image_t1", "image_t2"]
    original_filename: str


class CreateMessageRequest(BaseModel):
    """Create a natural-language task in one conversation."""

    content: str = Field(min_length=1, max_length=8000)
    assets: List[AssetReference] = Field(default_factory=list, max_length=2)
    client_request_id: str = Field(min_length=1, max_length=128)
    response_language: Literal["auto", "zh", "en"] = "auto"


class TaskAcceptedResponse(BaseModel):
    """Links returned immediately after durable task submission."""

    task_id: str
    state: str
    snapshot_url: str
    events_url: str
    cancel_url: Optional[str] = None
    submitted_at: Optional[str] = None


class TaskSnapshotResponse(BaseModel):
    """Authoritative browser-safe task snapshot."""

    task_id: str
    conversation_id: str
    content: str
    assets: List[PersistedAssetReference]
    state: str
    stage: str
    cancel_requested: bool
    created_at: str
    updated_at: str
    result: Optional[Dict[str, Any]] = None
    source: str = "conversation"
    requested_module: Optional[str] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)
    retry_of_task_id: Optional[str] = None
    retry_mode: str = "full"
    plan: List[Dict[str, Any]] = Field(default_factory=list)


class TaskListResponse(BaseModel):
    """Bounded newest-first task snapshot collection."""

    items: List[TaskSnapshotResponse]


class ModuleCapabilityResponse(BaseModel):
    """One browser-safe module capability entry."""

    name: str
    display_name: str
    description: str
    enabled: bool
    runtime_state: str
    required_asset_roles: List[str]
    required_parameters: List[str]
    optional_parameters: Dict[str, Dict[str, Any]]
    result_artifact_kinds: List[str]
    input_schema_version: str
    output_schema_version: str


class ModuleCatalogResponse(BaseModel):
    """Complete fixed module catalog."""

    items: List[ModuleCapabilityResponse]


class CreateSessionRequest(BaseModel):
    """Create a browser session."""

    client_name: str = Field(default="starvision-web", max_length=64)
    locale: str = Field(default="zh-CN", min_length=2, max_length=16)


class SessionResponse(BaseModel):
    """Browser-safe session metadata."""

    session_id: str
    locale: str
    created_at: str
    expires_at: str


class CreateConversationRequest(BaseModel):
    """Create one session-owned conversation."""

    title: str = Field(default="新会话", max_length=200)


class ConversationResponse(BaseModel):
    """Browser-safe conversation metadata."""

    conversation_id: str
    title: str
    created_at: str
    updated_at: str


class ConversationListResponse(BaseModel):
    """Cursor-ready first page of conversations."""

    items: List[ConversationResponse]
    next_cursor: Optional[str] = None
    has_more: bool = False


class MessageResponse(BaseModel):
    """One user or assistant message in a conversation."""

    message_id: str
    role: Literal["user", "assistant"]
    content: str
    assets: List[PersistedAssetReference]
    task_id: Optional[str] = None
    created_at: str


class MessageListResponse(BaseModel):
    """Cursor-ready conversation message page."""

    items: List[MessageResponse]
    next_cursor: Optional[str] = None
    has_more: bool = False


class AssetResponse(BaseModel):
    """Browser-safe metadata for a validated uploaded image."""

    asset_id: str
    status: str
    original_filename: str
    media_type: str
    size_bytes: int
    sha256: str
    width: int
    height: int
    bands: int
    preview_url: str
    created_at: str


class DirectModuleExecutionRequest(BaseModel):
    """Submit one explicit module call through the shared durable queue."""

    client_request_id: str = Field(min_length=1, max_length=128)
    conversation_id: Optional[str] = Field(default=None, max_length=128)
    content: Optional[str] = Field(default=None, min_length=1, max_length=4000)
    assets: List[AssetReference] = Field(min_length=1, max_length=2)
    parameters: Dict[str, Any] = Field(default_factory=dict)


class ArtifactResponse(BaseModel):
    """Browser-safe generated file metadata."""

    artifact_id: str
    task_id: str
    step_id: Optional[str] = None
    kind: str
    media_type: str
    size_bytes: int
    sha256: str
    width: Optional[int] = None
    height: Optional[int] = None
    download_url: str
    created_at: str


class RetryTaskRequest(BaseModel):
    """Create a new auditable task from a failed terminal task."""

    client_request_id: str = Field(min_length=1, max_length=128)
    mode: Literal["full", "failed_steps"] = "full"
