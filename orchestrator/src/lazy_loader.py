"""
延迟加载器 — Lazy Module Loader

只在模块被实际调用时才加载其模型权重。

确保:
1. 系统启动快（不加载所有模型权重）
2. 显存占用低（只加载当前任务需要的模块）
3. 符合太空智算场景的"按需使用"原则

队员A 负责维护。
"""

import torch
import logging

logger = logging.getLogger(__name__)


class LazyModuleLoader:
    """
    延迟加载器：管理模块的按需加载与卸载。

    工作流程:
      - 首次调用时加载模型权重到显存
      - 长时间不使用的模块自动卸载
      - 追踪当前显存使用
    """

    def __init__(self, registry):
        self.registry = registry
        self.loaded_modules: set = set()
        self._last_used: dict = {}

    def ensure_loaded(self, module_name: str):
        """
        确保指定模块已加载（如未加载则加载）。

        Args:
            module_name: 模块名称

        Raises:
            ValueError: 模块不存在
        """
        if module_name in self.loaded_modules:
            self._last_used[module_name] = 0  # reset timer
            return

        module = self.registry.get(module_name)
        if module is None:
            raise ValueError(f"Module '{module_name}' not found in registry")

        # BaseModule v1 initializes eagerly. Treat an existing model as loaded
        # instead of calling _load_model() a second time.
        if getattr(module, "model", None) is not None:
            self.loaded_modules.add(module_name)
            self._last_used[module_name] = 0
            return

        logger.info(f"[LazyLoader] Loading {module_name}...")
        module.model = module._load_model()
        if module.model is None:
            raise RuntimeError(
                f"Module '{module_name}' returned no model from _load_model()"
            )
        self.loaded_modules.add(module_name)
        self._last_used[module_name] = 0
        logger.info(f"[LazyLoader] {module_name} loaded "
                    f"(GPU: {self._allocated_gb():.1f} GB)")

    def unload(self, module_name: str):
        """
        卸载模块以释放显存。

        Args:
            module_name: 模块名称
        """
        if module_name not in self.loaded_modules:
            return

        module = self.registry.get(module_name)
        if module is None:
            return

        model = module.model
        close = getattr(model, "close", None)
        if callable(close):
            close()
        module.model = None
        self.loaded_modules.discard(module_name)
        self._last_used.pop(module_name, None)

        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info(f"[LazyLoader] {module_name} unloaded "
                    f"(GPU: {self._allocated_gb():.1f} GB)")

    def unload_idle(self, max_idle_calls: int = 10):
        """
        卸载长时间未使用的模块。

        Args:
            max_idle_calls: 最大闲置调用次数
        """
        to_unload = []
        for name in list(self.loaded_modules):
            self._last_used[name] = self._last_used.get(name, 0) + 1
            if self._last_used[name] >= max_idle_calls:
                to_unload.append(name)

        for name in to_unload:
            self.unload(name)

    @property
    def memory_usage(self) -> dict:
        """返回当前显存使用情况"""
        gb = 1024 ** 3
        return {
            "allocated_gb": (
                round(torch.cuda.memory_allocated() / gb, 2)
                if torch.cuda.is_available()
                else 0.0
            ),
            "reserved_gb": (
                round(torch.cuda.memory_reserved() / gb, 2)
                if torch.cuda.is_available()
                else 0.0
            ),
            "loaded_modules": list(self.loaded_modules),
        }

    @staticmethod
    def _allocated_gb() -> float:
        """Return allocated CUDA memory without requiring a CUDA device."""
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.memory_allocated() / 1024 ** 3
