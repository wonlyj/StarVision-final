"""Execution contracts for orchestrated module calls."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class PlanValidationError(ValueError):
    """Raised when a task plan violates the execution contract."""


@dataclass(frozen=True)
class ResultBinding:
    """Map one declared module input field to a previous task result."""

    source_task_id: str
    source_path: str = ""

    @classmethod
    def from_value(cls, value: Any) -> "ResultBinding":
        """Parse a binding from a dictionary or ``task_id:path`` string."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            task_id, separator, path = value.partition(":")
            if not task_id:
                raise PlanValidationError("Binding source task ID cannot be empty")
            return cls(task_id, path if separator else "")
        if isinstance(value, dict):
            task_id = value.get("task_id") or value.get("source_task_id")
            if not isinstance(task_id, str) or not task_id:
                raise PlanValidationError(
                    "Binding must define a non-empty 'task_id'"
                )
            path = value.get("output") or value.get("source_path") or ""
            if not isinstance(path, str):
                raise PlanValidationError("Binding output path must be a string")
            return cls(task_id, path)
        raise PlanValidationError(
            f"Unsupported input binding value: {type(value).__name__}"
        )

    def to_dict(self) -> Dict[str, str]:
        """Return a JSON-serializable representation."""
        return {
            "task_id": self.source_task_id,
            "output": self.source_path,
        }


@dataclass
class TaskPlan:
    """One module invocation in an execution plan."""

    tool_name: str
    inputs: Dict[str, Any]
    depends_on: List[str] = field(default_factory=list)
    label: str = ""
    task_id: str = ""
    input_bindings: Dict[str, ResultBinding] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "task_id": self.task_id,
            "tool": self.tool_name,
            "inputs": self.inputs,
            "depends_on": list(self.depends_on),
            "input_bindings": {
                field_name: binding.to_dict()
                for field_name, binding in self.input_bindings.items()
            },
            "label": self.label,
        }


@dataclass
class ExecutionStep:
    """Execution state and result for one task."""

    plan: TaskPlan
    status: str = "pending"
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    duration_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "task_id": self.plan.task_id,
            "tool": self.plan.tool_name,
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "error_type": self.error_type,
            "duration_ms": self.duration_ms,
        }


@dataclass
class ExecutionContext:
    """Results and statuses produced while executing one plan."""

    plan: List[TaskPlan]
    steps: List[ExecutionStep] = field(default_factory=list)
    results: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def record(self, step: ExecutionStep) -> None:
        """Record one completed, failed, or skipped task."""
        task_id = step.plan.task_id
        if any(existing.plan.task_id == task_id for existing in self.steps):
            raise PlanValidationError(
                f"Execution step for task '{task_id}' was recorded twice"
            )
        self.steps.append(step)
        if step.status == "success" and step.result is not None:
            self.results[task_id] = step.result

    def is_successful(self, task_id: str) -> bool:
        """Return whether a task completed successfully."""
        return task_id in self.results

    def get_result(self, task_id: str) -> Dict[str, Any]:
        """Return a successful task result."""
        if task_id not in self.results:
            raise KeyError(f"No successful result for task '{task_id}'")
        return self.results[task_id]

    def get_output(self, task_id: str, output_path: str = "") -> Any:
        """Resolve a dotted output path from a successful task result."""
        value: Any = self.get_result(task_id)
        if not output_path:
            return value

        for component in output_path.split("."):
            if isinstance(value, dict) and component in value:
                value = value[component]
                continue
            if isinstance(value, list) and component.isdigit():
                index = int(component)
                if 0 <= index < len(value):
                    value = value[index]
                    continue
            raise KeyError(
                f"Output path '{output_path}' does not exist in task "
                f"'{task_id}' result"
            )
        return value

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable execution report."""
        return {
            "plan": [task.to_dict() for task in self.plan],
            "steps": [step.to_dict() for step in self.steps],
            "results": self.results,
        }


@dataclass
class ProcessResult:
    """Detailed result for one user query."""

    query: str
    intent: Dict[str, Any]
    plan: List[TaskPlan]
    context: ExecutionContext
    response: str

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable process result."""
        return {
            "query": self.query,
            "intent": self.intent,
            "plan": [task.to_dict() for task in self.plan],
            "execution": self.context.to_dict(),
            "response": self.response,
        }
