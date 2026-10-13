"""Stable backend domain errors."""


class BackendError(Exception):
    """Base class for expected backend failures."""


class IdempotencyConflict(BackendError):
    """Raised when a client request key is reused with another payload."""


class TaskNotFound(BackendError):
    """Raised when a task is missing or belongs to another session."""


class SessionRequired(BackendError):
    """Raised when no valid browser or development session is present."""


class SessionNotFound(BackendError):
    """Raised when a browser session is missing, expired, or revoked."""


class ConversationNotFound(BackendError):
    """Raised when a conversation is missing or belongs to another session."""


class AssetNotFound(BackendError):
    """Raised when an asset is missing or belongs to another session."""


class UnsupportedMediaType(BackendError):
    """Raised when uploaded bytes are not a supported, decodable image."""


class PayloadTooLarge(BackendError):
    """Raised when an upload exceeds a configured resource limit."""


class InvalidModuleRequest(BackendError):
    """Raised when direct module assets or parameters violate its contract."""

    def __init__(
        self,
        message: str,
        code: str = "INVALID_MODULE_PARAMETERS",
    ) -> None:
        super().__init__(message)
        self.code = code


class QueueFull(BackendError):
    """Raised when the bounded durable queue cannot accept more work."""


class RateLimited(BackendError):
    """Raised when one Session submits too many new tasks per minute."""


class InvalidCursor(BackendError):
    """Raised when a list cursor is malformed or out of range."""


class ArtifactNotFound(BackendError):
    """Raised when an artifact is missing or belongs to another session."""


class InvalidTaskState(BackendError):
    """Raised when an operation is not valid for the current task state."""


class AssetInUse(BackendError):
    """Raised when a non-terminal task still references an asset."""
