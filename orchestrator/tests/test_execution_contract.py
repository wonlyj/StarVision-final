import pytest

from orchestrator.src.agent import StarVisionAgent
from orchestrator.src.execution import (
    PlanValidationError,
    ResultBinding,
    TaskPlan,
)
from orchestrator.src.tool_registry import ToolRegistry


class ContractTool:
    description = "contract test tool"
    version = "0.1.0"
    output_schema = {}
    supported_datasets = []
    weight_files = {}

    def __init__(
        self,
        module_name,
        properties=None,
        result=None,
        eager=False,
    ):
        self.module_name = module_name
        self.input_schema = {
            "type": "object",
            "required": [],
            "properties": properties or {},
            "additionalProperties": False,
        }
        self.result = result or {
            "status": "success",
            "module": module_name,
            "module_version": self.version,
            "inference_time_ms": 1.0,
            "value": module_name,
        }
        self.calls = []
        self.load_calls = 0
        self.model = object() if eager else None

    def _load_model(self):
        self.load_calls += 1
        return object()

    def __call__(self, inputs):
        extra = set(inputs) - set(self.input_schema["properties"])
        if extra:
            raise ValueError(f"Undeclared fields: {sorted(extra)}")
        self.calls.append(inputs)
        return dict(self.result)

    def get_capability_description(self):
        return self.description


def build_contract_agent(*tools):
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return StarVisionAgent(registry, config={})


def test_duplicate_tool_calls_keep_distinct_task_results():
    tool = ContractTool("repeat")
    agent = build_contract_agent(tool)
    plan = [
        TaskPlan("repeat", {}, task_id="repeat_first"),
        TaskPlan("repeat", {}, task_id="repeat_second"),
    ]

    context = agent.execute_plan(plan)

    assert [step.plan.task_id for step in context.steps] == [
        "repeat_first",
        "repeat_second",
    ]
    assert set(context.results) == {"repeat_first", "repeat_second"}
    assert len(tool.calls) == 2


def test_dependency_failure_skips_only_dependent_tasks():
    failed = ContractTool(
        "failed",
        result={
            "status": "error",
            "module": "failed",
            "module_version": "0.1.0",
            "inference_time_ms": 1.0,
            "error": "bad input",
            "error_type": "ValueError",
        },
    )
    dependent = ContractTool("dependent")
    independent = ContractTool("independent")
    agent = build_contract_agent(failed, dependent, independent)
    plan = [
        TaskPlan("failed", {}, task_id="source"),
        TaskPlan(
            "dependent",
            {},
            depends_on=["source"],
            task_id="dependent_task",
        ),
        TaskPlan("independent", {}, task_id="independent_task"),
    ]

    context = agent.execute_plan(plan)
    statuses = {
        step.plan.task_id: step.status for step in context.steps
    }

    assert statuses == {
        "source": "failed",
        "independent_task": "success",
        "dependent_task": "skipped",
    }
    assert not dependent.calls
    assert len(independent.calls) == 1


def test_explicit_binding_uses_only_declared_schema_field():
    producer = ContractTool(
        "producer",
        result={
            "status": "success",
            "module": "producer",
            "module_version": "0.1.0",
            "inference_time_ms": 1.0,
            "payload": {"region": "north"},
        },
    )
    consumer = ContractTool(
        "consumer",
        properties={"region": {"type": "string"}},
    )
    agent = build_contract_agent(producer, consumer)
    plan = [
        TaskPlan("producer", {}, task_id="produce"),
        TaskPlan(
            "consumer",
            {},
            task_id="consume",
            input_bindings={
                "region": ResultBinding("produce", "payload.region"),
            },
        ),
    ]

    context = agent.execute_plan(plan)

    assert context.is_successful("consume")
    assert consumer.calls == [{"region": "north"}]


def test_binding_to_undeclared_field_fails_without_polluting_input():
    producer = ContractTool("producer")
    consumer = ContractTool("consumer")
    agent = build_contract_agent(producer, consumer)
    plan = [
        TaskPlan("producer", {}, task_id="produce"),
        TaskPlan(
            "consumer",
            {},
            task_id="consume",
            input_bindings={
                "hidden_context": ResultBinding("produce", "value"),
            },
        ),
    ]

    context = agent.execute_plan(plan)
    step = next(
        item for item in context.steps
        if item.plan.task_id == "consume"
    )

    assert step.status == "failed"
    assert step.error_type == "PlanValidationError"
    assert not consumer.calls


def test_cycle_and_unknown_dependency_are_rejected():
    tool = ContractTool("tool")
    agent = build_contract_agent(tool)

    with pytest.raises(PlanValidationError, match="cycle"):
        agent.execute_plan([
            TaskPlan("tool", {}, ["second"], task_id="first"),
            TaskPlan("tool", {}, ["first"], task_id="second"),
        ])

    with pytest.raises(PlanValidationError, match="Unknown dependency"):
        agent.execute_plan([
            TaskPlan("tool", {}, ["missing"], task_id="only"),
        ])


def test_lazy_loader_does_not_reload_eager_model():
    eager = ContractTool("eager", eager=True)
    agent = build_contract_agent(eager)

    agent.execute_plan([TaskPlan("eager", {}, task_id="run")])

    assert eager.load_calls == 0
    assert "eager" in agent.loader.loaded_modules


def test_process_detailed_exposes_context_and_task_ids():
    counter = ContractTool(
        "object_counting",
        properties={
            "image": {"type": "string"},
            "object_type": {"type": "string"},
        },
    )
    counter.input_schema["required"] = ["image", "object_type"]
    agent = build_contract_agent(counter)

    result = agent.process_detailed(
        "图中有多少艘船？",
        {"image": "scene.png"},
    )

    assert result.plan[0].task_id == "object_counting_1"
    assert result.context.is_successful("object_counting_1")
    assert result.to_dict()["response"] == result.response
