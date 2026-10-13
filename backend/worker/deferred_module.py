"""Worker-only deferred wrapper that avoids eager BaseModule construction."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Dict

from modules.base_module import BaseModule


class DeferredModuleFactory:
    """Expose module metadata and create a BaseModule only on demand."""

    def __init__(
        self,
        module_path: str,
        class_name: str,
        config: Dict[str, Any],
    ) -> None:
        module_class = getattr(import_module(module_path), class_name)
        if not issubclass(module_class, BaseModule):
            raise TypeError(f"{class_name} must inherit BaseModule")
        self._module_class = module_class
        self.config = dict(config)
        self.module_name = str(module_class.module_name)
        self.description = str(module_class.description)
        self.version = str(module_class.version)
        self.input_schema = module_class.input_schema
        self.output_schema = module_class.output_schema
        self.supported_datasets = module_class.supported_datasets
        self.weight_files = module_class.weight_files

    def create(self) -> BaseModule:
        """Construct the real BaseModule only inside the GPU Worker."""
        return self._module_class(self.config)

    def get_capability_description(self) -> str:
        """Build the standard capability JSON from class-level metadata."""
        return BaseModule.get_capability_description(self)
