"""
工具注册中心 — Tool Registry

负责:
- 注册所有遥感任务模块
- 按名称查找模块
- 提供可用工具列表（供 MLLM 调度使用）
- 统一调用模块

队员A 负责维护。
"""

import logging
from typing import Dict, Optional, Protocol, Union

from modules.base_module import BaseModule

logger = logging.getLogger(__name__)


class ModuleFactory(Protocol):
    """Metadata plus a deferred constructor for one BaseModule."""

    module_name: str
    description: str
    version: str
    input_schema: Dict
    output_schema: Dict

    def create(self) -> BaseModule:
        """Construct the contract-compliant task module on demand."""
        ...

    def get_capability_description(self) -> str:
        """Return the standard capability description without creation."""
        ...


ModuleDescriptor = Union[BaseModule, ModuleFactory]


class ToolRegistry:
    """
    工具注册中心。

    管理所有遥感任务模块的注册、发现与调用。
    """

    def __init__(self) -> None:
        self._tools: Dict[str, BaseModule] = {}
        self._factories: Dict[str, ModuleFactory] = {}

    def register(self, module: BaseModule) -> None:
        """
        注册一个模块。

        Args:
            module: 继承 BaseModule 的模块实例

        Raises:
            ValueError: 如果模块名称重复
        """
        name = module.module_name
        if name in self._tools or name in self._factories:
            raise ValueError(f"Module '{name}' already registered!")
        self._tools[name] = module
        logger.info(f"[Registry] Registered: {name} (v{module.version})")

    def register_factory(self, factory: ModuleFactory) -> None:
        """Register metadata without constructing the eager BaseModule."""
        name = factory.module_name
        if name in self._tools or name in self._factories:
            raise ValueError(f"Module '{name}' already registered!")
        self._factories[name] = factory
        logger.info(
            "[Registry] Registered deferred: %s (v%s)",
            name,
            factory.version,
        )

    def unregister(self, name: str) -> None:
        """注销一个模块"""
        existed = name in self._tools or name in self._factories
        if name in self._tools:
            del self._tools[name]
        self._factories.pop(name, None)
        if existed:
            logger.info(f"[Registry] Unregistered: {name}")

    def get(self, name: str) -> Optional[BaseModule]:
        """获取指定模块"""
        if name not in self._tools and name in self._factories:
            module = self._factories[name].create()
            if not isinstance(module, BaseModule):
                raise TypeError(
                    f"Factory for '{name}' must create a BaseModule"
                )
            if module.module_name != name:
                raise ValueError(
                    f"Factory for '{name}' created '{module.module_name}'"
                )
            self._tools[name] = module
        return self._tools.get(name)

    def describe(self, name: str) -> Optional[ModuleDescriptor]:
        """Return capability metadata without instantiating a module."""
        return self._tools.get(name) or self._factories.get(name)

    def list_tools(self) -> Dict[str, str]:
        """列出所有可用工具及其描述"""
        names = dict(self._factories)
        names.update(self._tools)
        return {name: tool.description for name, tool in names.items()}

    def get_tool_prompts(self) -> str:
        """
        生成所有工具的文本描述，嵌入 MLLM 的 System Prompt。
        MLLM 通过阅读此描述来了解可以调用哪些工具。
        """
        prompts = ["Available Tools:\n"]
        for name in self.list_tools():
            tool = self.describe(name)
            if tool is None:
                continue
            prompts.append(f"--- {name} ---")
            prompts.append(tool.get_capability_description())
            prompts.append("")
        return "\n".join(prompts)

    def call(self, name: str, inputs: Dict) -> Dict:
        """
        调用指定模块。

        Args:
            name: 模块名称
            inputs: 输入字典

        Returns:
            模块输出字典

        Raises:
            KeyError: 模块不存在
        """
        if name not in self._tools and name not in self._factories:
            return {
                "status": "error",
                "error": f"Tool '{name}' not found. "
                         f"Available: {list(self.list_tools())}",
            }
        module = self.get(name)
        if module is None:
            raise KeyError(name)
        return module(inputs)


# ──── 全局单例 ────
_registry: Optional[ToolRegistry] = None


def get_registry() -> ToolRegistry:
    """获取全局工具注册中心单例"""
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry
