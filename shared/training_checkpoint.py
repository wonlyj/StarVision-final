"""Portable, identity-bound checkpoints for controlled training runs."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Sequence
import json
import random

import numpy as np
import torch
from torch import nn


def canonical_run_identity(payload: Mapping[str, Any]) -> str:
    """Hash a semantic run description independent of JSON formatting or OS."""
    encoded = json.dumps(
        dict(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def capture_rng_state() -> dict[str, Any]:
    """Capture CPU-loadable Python, NumPy, torch, and CUDA RNG states."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": (
            [state.cpu() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else []
        ),
    }


def restore_rng_state(payload: Mapping[str, Any]) -> None:
    """Restore RNG state loaded on CPU; CUDA state is restored only when present."""
    random.setstate(payload["python"])
    np.random.set_state(payload["numpy"])
    torch.set_rng_state(payload["torch_cpu"].cpu().to(dtype=torch.uint8))
    cuda_states = payload.get("torch_cuda", [])
    if cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [state.cpu().to(dtype=torch.uint8) for state in cuda_states]
        )


def save_training_checkpoint(
    path: str | Path,
    *,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    best_metric: float,
    history: Sequence[Mapping[str, Any]],
    run_identity: str,
) -> Path:
    """Atomically save the latest resumable state for one exact run identity."""
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(f"{target.suffix}.tmp")
    torch.save(
        {
            "format_version": 1,
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_metric": float(best_metric),
            "history": [dict(row) for row in history],
            "run_identity": str(run_identity),
            "rng_state": capture_rng_state(),
        },
        temporary,
    )
    temporary.replace(target)
    return target


def load_training_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    expected_run_identity: str,
) -> dict[str, Any]:
    """Restore a checkpoint after strictly validating its semantic identity."""
    checkpoint = Path(path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping) or payload.get("format_version") != 1:
        raise ValueError("Unsupported training checkpoint format")
    if payload.get("run_identity") != expected_run_identity:
        raise ValueError(
            "Training checkpoint identity does not match the requested run"
        )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    scaler_state = payload.get("scaler_state_dict")
    if scaler is not None and scaler_state is not None:
        scaler.load_state_dict(scaler_state)
    restore_rng_state(payload["rng_state"])
    return dict(payload)


__all__ = (
    "canonical_run_identity",
    "capture_rng_state",
    "load_training_checkpoint",
    "restore_rng_state",
    "save_training_checkpoint",
)
