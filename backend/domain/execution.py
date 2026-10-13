"""Deep execution seam shared by real and fake Worker adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Protocol, Tuple

from backend.domain.models import TaskSnapshot
from orchestrator.src.execution_hooks import (
    CancellationToken,
    ExecutionObserver,
)


@dataclass(frozen=True)
class ExecutionRequest:
    """Worker-resolved request; browser asset IDs have become safe paths."""

    task: TaskSnapshot
    images: Dict[str, Path]
    previous_result: Dict[str, Any] | None = None


@dataclass(frozen=True)
class NormalizedStepResult:
    """Browser-safe result for one module step."""

    step_id: str
    module_name: str
    status: str
    summary: str
    data: Dict[str, Any]
    artifacts: Tuple[Dict[str, Any], ...] = ()
    schema_version: str = "1.0"

    def to_dict(self) -> Dict[str, Any]:
        """Return the public JSON representation of one step result."""
        return {
            "step_id": self.step_id,
            "module_name": self.module_name,
            "status": self.status,
            "summary": self.summary,
            "data": self.data,
            "artifacts": list(self.artifacts),
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True)
class ExecutionOutcome:
    """Complete, normalized result committed by a Worker."""

    response: str
    results: Tuple[NormalizedStepResult, ...] = ()
    plan: Tuple[Dict[str, Any], ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_task_result(self) -> Dict[str, Any]:
        """Return the complete public task result payload."""
        return {
            "response": self.response,
            "plan": list(self.plan),
            "results": [item.to_dict() for item in self.results],
            **self.metadata,
        }


class TaskExecutor(Protocol):
    """One deep boundary hiding model registration and orchestration."""

    registry_names: Tuple[str, ...]

    def execute(
        self,
        request: ExecutionRequest,
        observer: ExecutionObserver,
        cancellation: CancellationToken,
    ) -> ExecutionOutcome:
        """Execute one resolved task with observation and cancellation."""
        ...


class ModuleExecutionFailure(RuntimeError):
    """Stable Worker-facing failure raised for module-reported errors."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
