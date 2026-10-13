"""Process-wide shared MLLM and LoRA adapter runtime."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, ContextManager, Dict, Iterator, Mapping, Optional, Protocol
import gc
import logging

from shared.generation import prepare_generation_inputs


logger = logging.getLogger(__name__)


class MLLMRuntimeError(RuntimeError):
    """Base error raised by the shared MLLM runtime."""


class MLLMRuntimeBusyError(MLLMRuntimeError):
    """Raised when an unload is requested during an active session."""


@dataclass(frozen=True)
class MLLMRuntimeSpec:
    """Configuration that uniquely identifies one shared base model."""

    model_path: str
    device: str = "cuda:0"
    precision: str = "int4"
    fallback_precisions: tuple[str, ...] = ("int8", "fp16")
    trust_remote_code: bool = True
    local_files_only: bool = True
    max_loaded_adapters: int = 1

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "MLLMRuntimeSpec":
        """Build a runtime specification from global or module config."""
        if isinstance(config.get("shared_mllm"), Mapping):
            source = config["shared_mllm"]
            system = config
        else:
            source = config.get("orchestrator", config)
            system = config.get("system", config)

        model_path = source.get("model_path") or source.get("mllm_model") or ""
        precision = source.get("precision") or source.get(
            "mllm_precision", "int4"
        )
        device = source.get("device") or system.get("device", "cuda:0")
        fallback = source.get(
            "fallback_precisions",
            source.get("mllm_fallback_precisions", ("int8", "fp16")),
        )
        if isinstance(fallback, str):
            fallback = (fallback,)
        else:
            fallback = tuple(fallback)

        local_files_only = source.get(
            "local_files_only",
            source.get("mllm_local_files_only", True),
        )
        max_loaded_adapters = source.get(
            "max_loaded_adapters",
            source.get("mllm_max_loaded_adapters", 1),
        )
        return cls(
            model_path=str(model_path),
            device=str(device),
            precision=str(precision),
            fallback_precisions=tuple(str(item) for item in fallback),
            trust_remote_code=bool(source.get("trust_remote_code", True)),
            local_files_only=bool(local_files_only),
            max_loaded_adapters=int(max_loaded_adapters),
        )

    def cache_key(self) -> tuple[Any, ...]:
        """Return the process-wide cache key for this base model."""
        return (
            self.model_path,
            self.device,
            self.precision,
            self.fallback_precisions,
            self.trust_remote_code,
            self.local_files_only,
            self.max_loaded_adapters,
        )


class MLLMBackend(Protocol):
    """Backend contract used by the runtime and fake tests."""

    def load_base(
        self,
        spec: MLLMRuntimeSpec,
        precision: str,
    ) -> tuple[Any, Any]:
        """Load and return ``(model, processor)``."""

    def load_adapter(
        self,
        model: Any,
        adapter_name: str,
        adapter_path: str,
    ) -> Any:
        """Attach an adapter and return the current model wrapper."""

    def activation(
        self,
        model: Any,
        adapter_name: Optional[str],
    ) -> ContextManager[None]:
        """Return a context that activates one adapter or the base model."""

    def unload_adapter(self, model: Any, adapter_name: str) -> None:
        """Remove one loaded adapter."""

    def unload_base(self, model: Any, processor: Any) -> None:
        """Release backend resources."""


class TransformersMLLMBackend:
    """Transformers and PEFT implementation for Qwen2-VL."""

    def load_base(
        self,
        spec: MLLMRuntimeSpec,
        precision: str,
    ) -> tuple[Any, Any]:
        """Load one Qwen2-VL base model and processor."""
        import torch
        from transformers import (
            BitsAndBytesConfig,
            Qwen2VLForConditionalGeneration,
            Qwen2VLProcessor,
        )

        if spec.device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise MLLMRuntimeError(
                    "CUDA device requested but CUDA is unavailable"
                )
            device_index = (
                int(spec.device.split(":", 1)[1])
                if ":" in spec.device
                else 0
            )
            device_map: Any = {"": device_index}
        else:
            device_map = "cpu"

        dtype_by_precision = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "int8": torch.float16,
            "int4": torch.float16,
        }
        if precision not in dtype_by_precision:
            raise MLLMRuntimeError(
                f"Unsupported MLLM precision '{precision}'"
            )
        if not spec.device.startswith("cuda") and precision in {"int4", "int8"}:
            raise MLLMRuntimeError(
                f"{precision} bitsandbytes loading requires CUDA"
            )

        load_kwargs: Dict[str, Any] = {
            "dtype": dtype_by_precision[precision],
            "device_map": device_map,
            "trust_remote_code": spec.trust_remote_code,
            "local_files_only": spec.local_files_only,
        }
        if precision == "int4":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        elif precision == "int8":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
            )

        processor = Qwen2VLProcessor.from_pretrained(
            spec.model_path,
            trust_remote_code=spec.trust_remote_code,
            local_files_only=spec.local_files_only,
        )
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            spec.model_path,
            **load_kwargs,
        )
        if hasattr(model, "eval"):
            model.eval()
        return model, processor

    def load_adapter(
        self,
        model: Any,
        adapter_name: str,
        adapter_path: str,
    ) -> Any:
        """Load a PEFT adapter into the shared base model."""
        try:
            from peft import PeftModel
        except ImportError as error:
            raise MLLMRuntimeError(
                "PEFT is required to load LoRA adapters. "
                "Install project requirements in the StarVision environment."
            ) from error

        path = Path(adapter_path)
        if not path.exists():
            raise MLLMRuntimeError(
                f"LoRA adapter not found: {adapter_path}"
            )

        if isinstance(model, PeftModel):
            model.load_adapter(
                str(path),
                adapter_name=adapter_name,
                is_trainable=False,
            )
            return model
        return PeftModel.from_pretrained(
            model,
            str(path),
            adapter_name=adapter_name,
            is_trainable=False,
        )

    def activation(
        self,
        model: Any,
        adapter_name: Optional[str],
    ) -> ContextManager[None]:
        """Activate an adapter, or temporarily disable all adapters."""
        if adapter_name is not None:
            try:
                model.set_adapter(
                    adapter_name,
                    inference_mode=True,
                )
            except TypeError:
                model.set_adapter(adapter_name)
            return nullcontext()
        disable_adapter = getattr(model, "disable_adapter", None)
        if callable(disable_adapter):
            return disable_adapter()
        return nullcontext()

    def unload_adapter(self, model: Any, adapter_name: str) -> None:
        """Delete one PEFT adapter if supported by the installed version."""
        delete_adapter = getattr(model, "delete_adapter", None)
        if not callable(delete_adapter):
            raise MLLMRuntimeError(
                "The installed PEFT version cannot unload adapters"
            )
        delete_adapter(adapter_name)

    def unload_base(self, model: Any, processor: Any) -> None:
        """Release references and return cached CUDA memory."""
        del model
        del processor
        gc.collect()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@dataclass
class AdapterRecord:
    """Registered adapter state."""

    name: str
    path: str
    loaded: bool = False
    use_count: int = 0


@dataclass(frozen=True)
class MLLMSession:
    """Model and processor exposed during one serialized inference session."""

    model: Any
    processor: Any
    adapter_name: Optional[str]
    precision: str


class SharedMLLMHandle:
    """Lightweight module-facing handle to the shared runtime."""

    def __init__(
        self,
        runtime: "SharedMLLMRuntime",
        adapter_name: Optional[str] = None,
    ):
        self.runtime = runtime
        self.adapter_name = adapter_name
        self._closed = False

    @contextmanager
    def session(self) -> Iterator[MLLMSession]:
        """Open a serialized inference session."""
        if self._closed:
            raise MLLMRuntimeError("MLLM handle is closed")
        with self.runtime.session(self.adapter_name) as session:
            yield session

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        """Generate with the base model or this handle's adapter."""
        with self.session() as session:
            prepared = prepare_generation_inputs(
                kwargs,
                model=session.model,
                fallback_device=self.runtime.spec.device,
            )
            return session.model.generate(*args, **prepared)

    @property
    def processor(self) -> Any:
        """Return the shared processor, loading the base if necessary."""
        self.runtime.load()
        return self.runtime.processor

    def close(self) -> None:
        """Close this handle without unloading the process-wide base."""
        self._closed = True


class SharedMLLMRuntime:
    """Own one base model and serialize LoRA adapter activation."""

    def __init__(
        self,
        spec: MLLMRuntimeSpec,
        backend: Optional[MLLMBackend] = None,
    ):
        if not spec.model_path:
            raise MLLMRuntimeError("Shared MLLM model path is empty")
        if spec.max_loaded_adapters <= 0:
            raise MLLMRuntimeError(
                "max_loaded_adapters must be a positive integer"
            )
        self.spec = spec
        self.backend = backend or TransformersMLLMBackend()
        self._lock = RLock()
        self._model: Any = None
        self._processor: Any = None
        self._loaded_precision: Optional[str] = None
        self._load_count = 0
        self._active_sessions = 0
        self._adapters: "OrderedDict[str, AdapterRecord]" = OrderedDict()

    @property
    def model(self) -> Any:
        """Return the current shared model wrapper."""
        return self._model

    @property
    def processor(self) -> Any:
        """Return the shared processor."""
        return self._processor

    @property
    def loaded_precision(self) -> Optional[str]:
        """Return the precision that successfully loaded."""
        return self._loaded_precision

    def load(self) -> "SharedMLLMRuntime":
        """Load the base once, using configured precision fallbacks."""
        with self._lock:
            if self._model is not None:
                return self

            errors = []
            for precision in self._precision_attempts():
                try:
                    model, processor = self.backend.load_base(
                        self.spec,
                        precision,
                    )
                except Exception as error:
                    errors.append(f"{precision}: {error}")
                    logger.warning(
                        "[SharedMLLM] Load failed at %s: %s",
                        precision,
                        error,
                    )
                    self._clear_failed_load()
                    continue

                self._model = model
                self._processor = processor
                self._loaded_precision = precision
                self._load_count += 1
                logger.info(
                    "[SharedMLLM] Loaded %s at %s on %s",
                    self.spec.model_path,
                    precision,
                    self.spec.device,
                )
                return self

            raise MLLMRuntimeError(
                "All shared MLLM load attempts failed: "
                + "; ".join(errors)
            )

    def handle(
        self,
        adapter_name: Optional[str] = None,
        adapter_path: Optional[str] = None,
    ) -> SharedMLLMHandle:
        """Create a lightweight handle and optionally register an adapter."""
        if adapter_name is not None:
            if not adapter_path:
                raise MLLMRuntimeError(
                    f"Adapter path is required for '{adapter_name}'"
                )
            self.register_adapter(adapter_name, adapter_path)
        return SharedMLLMHandle(self, adapter_name)

    def register_adapter(self, adapter_name: str, adapter_path: str) -> None:
        """Register one adapter without loading model weights."""
        if not adapter_name:
            raise MLLMRuntimeError("Adapter name cannot be empty")
        normalized_path = str(Path(adapter_path).expanduser().resolve())
        with self._lock:
            existing = self._adapters.get(adapter_name)
            if existing is not None and existing.path != normalized_path:
                raise MLLMRuntimeError(
                    f"Adapter '{adapter_name}' is already registered from "
                    f"'{existing.path}'"
                )
            if existing is None:
                self._adapters[adapter_name] = AdapterRecord(
                    name=adapter_name,
                    path=normalized_path,
                )

    @contextmanager
    def session(
        self,
        adapter_name: Optional[str] = None,
    ) -> Iterator[MLLMSession]:
        """Serialize adapter switching for the full inference operation."""
        with self._lock:
            self.load()
            if adapter_name is not None:
                if adapter_name not in self._adapters:
                    raise MLLMRuntimeError(
                        f"Adapter '{adapter_name}' is not registered"
                    )
                self._ensure_adapter_loaded(adapter_name)
                record = self._adapters[adapter_name]
                record.use_count += 1
                self._adapters.move_to_end(adapter_name)

            self._active_sessions += 1
            try:
                with self.backend.activation(self._model, adapter_name):
                    yield MLLMSession(
                        model=self._model,
                        processor=self._processor,
                        adapter_name=adapter_name,
                        precision=self._loaded_precision or self.spec.precision,
                    )
            finally:
                self._active_sessions -= 1

    def unload_adapter(
        self,
        adapter_name: str,
        *,
        forget: bool = False,
    ) -> None:
        """Unload one adapter while optionally retaining its registration."""
        with self._lock:
            if self._active_sessions:
                raise MLLMRuntimeBusyError(
                    "Cannot unload an adapter during an active session"
                )
            record = self._adapters.get(adapter_name)
            if record is None:
                return
            if record.loaded and self._model is not None:
                self.backend.unload_adapter(self._model, adapter_name)
                record.loaded = False
            if forget:
                del self._adapters[adapter_name]

    def unload(self, *, force: bool = False) -> None:
        """Unload all adapters and the base model."""
        with self._lock:
            if self._active_sessions and not force:
                raise MLLMRuntimeBusyError(
                    "Cannot unload the shared MLLM during an active session"
                )
            if self._model is None:
                return
            for record in list(self._adapters.values()):
                if record.loaded:
                    try:
                        self.backend.unload_adapter(
                            self._model,
                            record.name,
                        )
                    except Exception as error:
                        logger.warning(
                            "[SharedMLLM] Cannot unload adapter %s: %s",
                            record.name,
                            error,
                        )
                    record.loaded = False
            self.backend.unload_base(self._model, self._processor)
            self._model = None
            self._processor = None
            self._loaded_precision = None

    def snapshot(self) -> Dict[str, Any]:
        """Return JSON-serializable runtime state for diagnostics."""
        with self._lock:
            return {
                "model_path": self.spec.model_path,
                "device": self.spec.device,
                "configured_precision": self.spec.precision,
                "loaded_precision": self._loaded_precision,
                "loaded": self._model is not None,
                "load_count": self._load_count,
                "active_sessions": self._active_sessions,
                "max_loaded_adapters": self.spec.max_loaded_adapters,
                "adapters": {
                    name: {
                        "path": record.path,
                        "loaded": record.loaded,
                        "use_count": record.use_count,
                    }
                    for name, record in self._adapters.items()
                },
            }

    def _precision_attempts(self) -> list[str]:
        if not self.spec.device.startswith("cuda"):
            return ["fp32"]

        attempts = [self.spec.precision, *self.spec.fallback_precisions]
        unique = []
        for precision in attempts:
            if precision not in unique:
                unique.append(precision)
        return unique

    def _ensure_adapter_loaded(self, adapter_name: str) -> None:
        record = self._adapters[adapter_name]
        if record.loaded:
            return

        loaded = [
            item
            for item in self._adapters.values()
            if item.loaded and item.name != adapter_name
        ]
        while len(loaded) >= self.spec.max_loaded_adapters:
            victim = loaded.pop(0)
            self.backend.unload_adapter(self._model, victim.name)
            victim.loaded = False

        self._model = self.backend.load_adapter(
            self._model,
            adapter_name,
            record.path,
        )
        record.loaded = True
        self._adapters.move_to_end(adapter_name)

    @staticmethod
    def _clear_failed_load() -> None:
        """Collect partial model state before the next precision attempt."""
        gc.collect()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_RUNTIMES: Dict[tuple[Any, ...], SharedMLLMRuntime] = {}
_RUNTIMES_LOCK = RLock()


def get_shared_mllm_runtime(
    config: Mapping[str, Any],
    *,
    backend: Optional[MLLMBackend] = None,
) -> SharedMLLMRuntime:
    """Return the process-wide runtime for a global or module config."""
    spec = MLLMRuntimeSpec.from_config(config)
    if backend is not None:
        return SharedMLLMRuntime(spec, backend=backend)

    key = spec.cache_key()
    with _RUNTIMES_LOCK:
        runtime = _RUNTIMES.get(key)
        if runtime is None:
            runtime = SharedMLLMRuntime(spec)
            _RUNTIMES[key] = runtime
        return runtime


def get_shared_mllm_handle(
    config: Mapping[str, Any],
    *,
    adapter_name: Optional[str] = None,
    adapter_path: Optional[str] = None,
) -> SharedMLLMHandle:
    """Return a module-facing handle to the process-wide runtime."""
    runtime = get_shared_mllm_runtime(config)
    return runtime.handle(adapter_name, adapter_path)


def clear_shared_mllm_runtimes() -> None:
    """Unload and clear all process-wide runtimes, primarily for tests."""
    with _RUNTIMES_LOCK:
        for runtime in _RUNTIMES.values():
            runtime.unload(force=True)
        _RUNTIMES.clear()
