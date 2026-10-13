"""Public observation and cooperative cancellation hooks."""

from __future__ import annotations

import pytest

from modules.base_module import BaseModule
from orchestrator.src.agent import StarVisionAgent
from orchestrator.src.execution import TaskPlan
from orchestrator.src.execution_hooks import ExecutionCancelled
from orchestrator.src.tool_registry import ToolRegistry


class HookTool:
    module_name = "hook_tool"
    description = "hook test"
    version = "1.0.0"
    input_schema = {"type": "object", "required": [], "properties": {}}
    output_schema = {}
    model = object()

    def __init__(self):
        self.calls = 0

    def __call__(self, _inputs):
        self.calls += 1
        return {"status": "success", "value": 7}

    def get_capability_description(self):
        return self.description


class RecordingObserver:
    def __init__(self):
        self.events = []

    def on_plan_created(self, plan):
        self.events.append(("plan", [item.task_id for item in plan]))

    def on_step_started(self, task):
        self.events.append(("started", task.task_id))

    def on_step_finished(self, step):
        self.events.append(("finished", step.plan.task_id, step.status))


class CancelBeforeExecution:
    def raise_if_cancelled(self):
        raise ExecutionCancelled("cancelled")


class CancelAfterModule:
    def __init__(self):
        self.checks = 0

    def raise_if_cancelled(self):
        self.checks += 1
        if self.checks >= 2:
            raise ExecutionCancelled("cancelled after module return")


def test_execute_plan_reports_public_step_lifecycle():
    registry = ToolRegistry()
    registry.register(HookTool())
    agent = StarVisionAgent(registry, config={})
    observer = RecordingObserver()

    context = agent.execute_plan(
        [TaskPlan("hook_tool", {}, task_id="step-1")],
        observer=observer,
    )

    assert context.results["step-1"]["value"] == 7
    assert observer.events == [
        ("plan", ["step-1"]),
        ("started", "step-1"),
        ("finished", "step-1", "success"),
    ]


def test_execute_plan_honors_cancellation_before_module_call():
    registry = ToolRegistry()
    registry.register(HookTool())
    agent = StarVisionAgent(registry, config={})

    with pytest.raises(ExecutionCancelled):
        agent.execute_plan(
            [TaskPlan("hook_tool", {}, task_id="step-1")],
            cancellation=CancelBeforeExecution(),
        )


def test_execute_plan_discards_result_cancelled_during_module_call():
    """A result returned after cancellation is never committed as success."""
    registry = ToolRegistry()
    tool = HookTool()
    registry.register(tool)
    agent = StarVisionAgent(registry, config={})

    with pytest.raises(ExecutionCancelled):
        agent.execute_plan(
            [TaskPlan("hook_tool", {}, task_id="step-1")],
            cancellation=CancelAfterModule(),
        )

    assert tool.calls == 1
    assert agent.last_execution_context.results == {}


def test_execute_plan_reuses_explicit_successful_results():
    """A failed-step retry does not call an already successful module again."""
    registry = ToolRegistry()
    tool = HookTool()
    registry.register(tool)
    agent = StarVisionAgent(registry, config={})

    context = agent.execute_plan(
        [TaskPlan("hook_tool", {}, task_id="step-1")],
        resume_results={
            "step-1": {"status": "success", "value": 5},
        },
    )

    assert tool.calls == 0
    assert context.results["step-1"]["value"] == 5
    assert context.steps[0].duration_ms == 0.0


def test_registry_factory_defers_base_module_creation_until_call():
    """Capability discovery must not construct an eager-loading module."""

    class FactoryModule(BaseModule):
        module_name = "hook_tool"
        description = "hook test"
        version = "1.0.0"
        input_schema = HookTool.input_schema
        output_schema = HookTool.output_schema

        def _load_model(self):
            return object()

        def preprocess(self, inputs):
            return inputs

        def infer(self, processed_inputs):
            return processed_inputs

        def postprocess(self, raw_outputs, inputs):
            return {"value": 7}

    class HookFactory:
        module_name = "hook_tool"
        description = "hook test"
        version = "1.0.0"
        input_schema = HookTool.input_schema
        output_schema = HookTool.output_schema

        def __init__(self):
            self.create_count = 0

        def create(self):
            self.create_count += 1
            return FactoryModule({"device": "cpu"})

        def get_capability_description(self):
            return self.description

    registry = ToolRegistry()
    factory = HookFactory()

    registry.register_factory(factory)

    assert registry.list_tools() == {"hook_tool": "hook test"}
    assert registry.describe("hook_tool") is factory
    assert factory.create_count == 0
    assert registry.call("hook_tool", {})["status"] == "success"
    assert factory.create_count == 1
