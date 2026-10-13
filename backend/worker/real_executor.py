"""Real StarVisionAgent executor used only by the single GPU Worker."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

from backend.domain.execution import (
    ExecutionOutcome,
    ExecutionRequest,
    ModuleExecutionFailure,
    NormalizedStepResult,
    TaskExecutor,
)
from backend.domain.module_catalog import MODULE_CATALOG
from backend.worker.deferred_module import DeferredModuleFactory
from backend.worker.result_adapter import ResultAdapter
from orchestrator.src.execution_hooks import CancellationToken, ExecutionObserver

if TYPE_CHECKING:
    from orchestrator.src.agent import StarVisionAgent


class StarVisionAgentExecutor(TaskExecutor):
    """Hide module discovery, orchestration, and result normalization."""

    registry_names = tuple(MODULE_CATALOG)

    def __init__(
        self,
        result_adapter: ResultAdapter,
        config_path: Optional[Path] = None,
    ) -> None:
        self.result_adapter = result_adapter
        self.config_path = config_path
        self._agent = None
        self._prepared_registry = None
        self._prepared_config = None

    def validate_registration(self) -> None:
        """Validate all module classes and required deployment paths sans CUDA."""
        self._prepare_registry()

    @property
    def loaded_module_names(self) -> tuple[str, ...]:
        """Return modules actually retained by the initialized lazy loader."""
        if self._agent is None:
            return ()
        loaded = getattr(self._agent.loader, "loaded_modules", ())
        return tuple(sorted(
            name
            for name in loaded
            if isinstance(name, str) and name in self.registry_names
        ))

    def execute(
        self,
        request: ExecutionRequest,
        observer: ExecutionObserver,
        cancellation: CancellationToken,
    ) -> ExecutionOutcome:
        """Execute one task through the lazily prepared real Agent."""
        agent = self._ensure_agent()
        images = {role: str(path) for role, path in request.images.items()}
        resume_results = _resume_results(request.previous_result)
        prior_normalized = _prior_normalized(request.previous_result)
        if request.task.requested_module:
            from orchestrator.src.execution import TaskPlan

            inputs = dict(request.task.parameters or {})
            inputs.update(images)
            plan = [TaskPlan(
                tool_name=request.task.requested_module,
                inputs=inputs,
                task_id=f"step_{request.task.task_id[4:16]}",
                label=request.task.requested_module,
            )]
            context = agent.execute_plan(
                plan,
                observer=observer,
                cancellation=cancellation,
                resume_results=resume_results,
            )
            response = "模块执行完成。"
        else:
            detailed = agent.process_detailed(
                request.task.content,
                images,
                observer=observer,
                cancellation=cancellation,
                resume_results=resume_results,
                response_language=str(
                    (request.task.parameters or {}).get(
                        "response_language",
                        "auto",
                    )
                ),
            )
            plan = detailed.plan
            context = detailed.context
            response = detailed.response

        normalized = []
        failed = []
        for step in context.steps:
            if step.status != "success" or step.result is None:
                if step.status == "failed":
                    failed.append(step)
                continue
            reused = prior_normalized.get(step.plan.task_id)
            if reused is not None:
                normalized.append(reused)
            else:
                normalized.append(self.result_adapter.adapt(
                    request.task,
                    step.plan.task_id,
                    step.plan.tool_name,
                    step.result,
                ))
        if failed and not normalized:
            raise ModuleExecutionFailure(
                "MODULE_EXECUTION_FAILED",
                "模块执行失败，请查看受保护的服务端日志。",
            )
        return ExecutionOutcome(
            response=response,
            results=tuple(normalized),
            plan=tuple(_public_plan(item) for item in plan),
            metadata={"partial": bool(failed)},
        )

    def release_task_resources(self) -> None:
        """Release task modules while retaining the process-wide MLLM base."""
        if self._agent is None:
            return
        should_release = bool(
            (self._prepared_config or {}).get("orchestrator", {}).get(
                "release_modules_after_task",
                True,
            )
        )
        if not should_release:
            return
        for module_name in tuple(self._agent.loader.loaded_modules):
            self._agent.loader.unload(module_name)

    def _ensure_agent(self) -> "StarVisionAgent":
        if self._agent is not None:
            return self._agent

        from orchestrator.src.agent import StarVisionAgent

        self._prepare_registry()
        self._agent = StarVisionAgent(
            self._prepared_registry,
            config=self._prepared_config,
        )
        return self._agent

    def _prepare_registry(self) -> None:
        if self._prepared_registry is not None:
            return

        from configs.loader import build_module_configs, load_config
        from modules import MODULE_SPECS
        from orchestrator.src.tool_registry import ToolRegistry

        config = load_config(
            str(self.config_path) if self.config_path is not None else None
        )
        module_configs = build_module_configs(config)
        registry = ToolRegistry()
        for module_name, (module_path, class_name) in MODULE_SPECS.items():
            module_config = module_configs.get(module_name, {})
            if not module_config.get("enabled", True):
                continue
            _validate_deployment_paths(module_name, module_config)
            registry.register_factory(DeferredModuleFactory(
                module_path,
                class_name,
                module_config,
            ))
        missing = set(MODULE_CATALOG) - set(registry.list_tools())
        if missing:
            raise ModuleExecutionFailure(
                "MODULE_NOT_READY",
                "Worker 模块目录不完整：" + ", ".join(sorted(missing)),
            )
        self._prepared_registry = registry
        self._prepared_config = config


def _public_plan(item) -> Dict[str, Any]:
    """Expose plan identity and dependencies without internal file paths."""
    return {
        "task_id": item.task_id,
        "tool": item.tool_name,
        "depends_on": list(item.depends_on),
        "label": item.label,
    }


def _prior_items(previous_result) -> list[Dict[str, Any]]:
    if not isinstance(previous_result, dict):
        return []
    items = previous_result.get("results")
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]


def _resume_results(previous_result) -> Dict[str, Dict[str, Any]]:
    """Rebuild the minimal raw success shape needed by the orchestrator."""
    reusable: Dict[str, Dict[str, Any]] = {}
    for item in _prior_items(previous_result):
        step_id = item.get("step_id")
        module_name = item.get("module_name")
        data = item.get("data")
        if (
            isinstance(step_id, str)
            and isinstance(module_name, str)
            and isinstance(data, dict)
            and item.get("status") == "success"
        ):
            reusable[step_id] = {
                "status": "success",
                "module": module_name,
                **data,
            }
    return reusable


def _prior_normalized(previous_result) -> Dict[str, NormalizedStepResult]:
    normalized: Dict[str, NormalizedStepResult] = {}
    for item in _prior_items(previous_result):
        step_id = item.get("step_id")
        module_name = item.get("module_name")
        data = item.get("data")
        if not (
            isinstance(step_id, str)
            and isinstance(module_name, str)
            and isinstance(data, dict)
            and item.get("status") == "success"
        ):
            continue
        artifacts = item.get("artifacts")
        normalized[step_id] = NormalizedStepResult(
            step_id=step_id,
            module_name=module_name,
            status="success",
            summary=str(item.get("summary") or "已复用成功步骤。"),
            data=data,
            artifacts=tuple(
                artifact
                for artifact in (artifacts or [])
                if isinstance(artifact, dict)
            ),
            schema_version=str(item.get("schema_version") or "1.0"),
        )
    return normalized


_REQUIRED_DEPLOYMENT_KEYS = {
    "change_detection": ("checkpoint",),
    "change_captioning": ("adapter_path",),
    "image_captioning": ("adapter_path",),
    "visual_qa": ("adapter_path",),
    "visual_grounding": ("checkpoint",),
    "object_counting": ("checkpoint",),
    "scene_classification": ("encoder_checkpoint", "checkpoint"),
    "semantic_segmentation": ("encoder_checkpoint", "checkpoint"),
}


def _validate_deployment_paths(
    module_name: str,
    module_config: Dict[str, Any],
) -> None:
    """Check the configured primary artifacts without loading a model."""
    missing = []
    for key in _REQUIRED_DEPLOYMENT_KEYS.get(module_name, ()):
        value = module_config.get(key)
        if not isinstance(value, str) or not Path(value).exists():
            missing.append(key)
    if missing:
        raise ModuleExecutionFailure(
            "WEIGHTS_MISSING",
            f"{module_name} 缺少已配置部署文件：" + ", ".join(missing),
        )
