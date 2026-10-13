"""Optional execution observation and cooperative cancellation contracts."""

from __future__ import annotations

from typing import Protocol, Sequence

from orchestrator.src.execution import ExecutionStep, TaskPlan


class ExecutionCancelled(RuntimeError):
    """Raised at a safe boundary when cancellation has been requested."""


class ExecutionObserver(Protocol):
    """Observe public plan and step lifecycle without transport coupling."""

    def on_plan_created(self, plan: Sequence[TaskPlan]) -> None:
        """Observe one validated execution plan."""
        ...

    def on_step_started(self, task: TaskPlan) -> None:
        """Observe a module step immediately before execution."""
        ...

    def on_step_finished(self, step: ExecutionStep) -> None:
        """Observe a newly executed terminal step."""
        ...

    def on_step_reused(self, step: ExecutionStep) -> None:
        """Observe a successful step reused during retry."""
        ...


class CancellationToken(Protocol):
    """Cooperative cancellation checked only at execution-safe boundaries."""

    def raise_if_cancelled(self) -> None:
        """Raise ExecutionCancelled when work must stop safely."""
        ...


class NullExecutionObserver:
    """Backward-compatible observer used by CLI and existing callers."""

    def on_plan_created(self, _plan: Sequence[TaskPlan]) -> None:
        """Ignore plan creation."""
        return None

    def on_step_started(self, _task: TaskPlan) -> None:
        """Ignore step start."""
        return None

    def on_step_finished(self, _step: ExecutionStep) -> None:
        """Ignore step completion."""
        return None

    def on_step_reused(self, _step: ExecutionStep) -> None:
        """Ignore step reuse."""
        return None


class NeverCancelled:
    """Backward-compatible token that never interrupts execution."""

    def raise_if_cancelled(self) -> None:
        """Return because this token never cancels."""
        return None
