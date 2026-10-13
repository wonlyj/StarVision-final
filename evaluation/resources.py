"""Low-overhead process and NVIDIA GPU resource sampling."""

from __future__ import annotations

import platform
import os
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import psutil


@dataclass
class ResourceSampler:
    interval_seconds: float = 0.05
    device_index: int = 0
    rss_bytes: list[int] = field(default_factory=list)
    gpu_used_bytes: list[int] = field(default_factory=list)
    process_gpu_used_bytes: list[int] = field(default_factory=list)
    torch_peak_allocated_bytes: int | None = None
    torch_peak_reserved_bytes: int | None = None
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None
    _nvml: Any = None
    _handle: Any = None
    _torch: Any = None

    def __enter__(self) -> "ResourceSampler":
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        except Exception:
            self._nvml = None
            self._handle = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.device_index)
                self._torch = torch
        except Exception:
            self._torch = None
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._torch is not None:
            try:
                self.torch_peak_allocated_bytes = int(
                    self._torch.cuda.max_memory_allocated(self.device_index)
                )
                self.torch_peak_reserved_bytes = int(
                    self._torch.cuda.max_memory_reserved(self.device_index)
                )
            except Exception:
                pass
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    def _sample_loop(self) -> None:
        process = psutil.Process()
        while not self._stop.is_set():
            try:
                self.rss_bytes.append(process.memory_info().rss)
            except Exception:
                pass
            if self._nvml is not None and self._handle is not None:
                try:
                    info = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                    self.gpu_used_bytes.append(int(info.used))
                except Exception:
                    pass
                try:
                    processes = None
                    for function_name in (
                        "nvmlDeviceGetComputeRunningProcesses_v3",
                        "nvmlDeviceGetComputeRunningProcesses_v2",
                        "nvmlDeviceGetComputeRunningProcesses",
                    ):
                        function = getattr(self._nvml, function_name, None)
                        if function is not None:
                            try:
                                processes = function(self._handle)
                                break
                            except Exception:
                                continue
                    for process in processes or []:
                        if int(process.pid) != os.getpid():
                            continue
                        used = int(process.usedGpuMemory)
                        unavailable = getattr(self._nvml, "NVML_VALUE_NOT_AVAILABLE", None)
                        if unavailable is None or used != int(unavailable):
                            self.process_gpu_used_bytes.append(used)
                        break
                except Exception:
                    pass
            self._stop.wait(self.interval_seconds)

    def summary(self) -> dict[str, Any]:
        process_peak = max(self.process_gpu_used_bytes, default=None)
        primary_field = None
        if process_peak is not None:
            primary_field = "peak_process_gpu_used_bytes"
        elif self.torch_peak_reserved_bytes is not None:
            primary_field = "peak_torch_reserved_bytes"
        return {
            "sample_interval_ms": round(self.interval_seconds * 1000, 3),
            "peak_process_rss_bytes": max(self.rss_bytes, default=None),
            "peak_process_gpu_used_bytes": process_peak,
            "process_gpu_measurement_scope": (
                "NVML compute-process usedGpuMemory for the current OS PID"
                if process_peak is not None
                else "unavailable; use the PyTorch allocator fields as a lower-bound diagnostic"
            ),
            "peak_torch_allocated_bytes": self.torch_peak_allocated_bytes,
            "peak_torch_reserved_bytes": self.torch_peak_reserved_bytes,
            "torch_gpu_measurement_scope": (
                "current process PyTorch CUDA allocator only; excludes CUDA context and non-PyTorch allocations"
            ),
            "peak_device_used_bytes": max(self.gpu_used_bytes, default=None),
            "device_gpu_measurement_scope": "whole NVIDIA device, including other processes",
            "gpu_measurement_scope": "whole NVIDIA device, including other processes",
            "report_primary_gpu_memory_field": primary_field,
            "samples": max(len(self.rss_bytes), len(self.gpu_used_bytes)),
        }


def latency_summary(values_ms: list[float]) -> dict[str, Any]:
    if not values_ms:
        return {"count": 0}
    ordered = sorted(values_ms)
    p95_index = max(0, min(len(ordered) - 1, int(0.95 * len(ordered) + 0.999999) - 1))
    return {
        "count": len(values_ms),
        "mean_ms": round(statistics.fmean(values_ms), 4),
        "median_ms": round(statistics.median(values_ms), 4),
        "p95_ms": round(ordered[p95_index], 4),
        "min_ms": round(ordered[0], 4),
        "max_ms": round(ordered[-1], 4),
    }


def environment_snapshot() -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_logical_count": psutil.cpu_count(logical=True),
        "cpu_physical_count": psutil.cpu_count(logical=False),
        "system_memory_bytes": psutil.virtual_memory().total,
        "timestamp_unix": time.time(),
    }
    try:
        import torch

        result.update({
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        })
    except Exception as exc:
        result["torch_probe_error"] = f"{type(exc).__name__}: {exc}"
    return result
