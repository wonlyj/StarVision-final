"""Shared helpers for real MLLM generation calls."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional


DEFAULT_GENERATE_METADATA_KEYS = frozenset({
    "prompt",
    "language",
    "style",
    "question",
    "question_type",
    "image_count",
    "return_tensors",
})


def strip_generate_metadata(
    model_inputs: Mapping[str, Any],
    *,
    metadata_keys: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Remove bookkeeping fields that must not reach ``model.generate``."""
    keys = set(DEFAULT_GENERATE_METADATA_KEYS)
    if metadata_keys is not None:
        keys.update(metadata_keys)
    return {
        key: value
        for key, value in model_inputs.items()
        if key not in keys
    }


def move_tensors_to_device(value: Any, device: Any) -> Any:
    """Recursively move tensor-like values to ``device``."""
    if device is None:
        return value
    if isinstance(value, dict):
        return {
            key: move_tensors_to_device(item, device)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [move_tensors_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_tensors_to_device(item, device) for item in value)

    mover = getattr(value, "to", None)
    if callable(mover) and not isinstance(value, (str, bytes)):
        try:
            return mover(device)
        except TypeError:
            return mover(device=device)
    return value


def resolve_model_device(model: Any, fallback: Any = None) -> Any:
    """Return a concrete model device when it can be discovered."""
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        try:
            first_parameter = next(parameters())
        except (StopIteration, TypeError):
            first_parameter = None
        if first_parameter is not None:
            device = getattr(first_parameter, "device", None)
            if device is not None:
                return device

    device = getattr(model, "device", None)
    if device is not None:
        return device
    return fallback


def prepare_generation_inputs(
    model_inputs: Mapping[str, Any],
    *,
    model: Any = None,
    fallback_device: Any = None,
    metadata_keys: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Clean generation kwargs and align tensor-like values to model device."""
    cleaned = strip_generate_metadata(
        model_inputs,
        metadata_keys=metadata_keys,
    )
    device = (
        resolve_model_device(model, fallback_device)
        if model is not None
        else fallback_device
    )
    return {
        key: move_tensors_to_device(value, device)
        for key, value in cleaned.items()
    }


def generate_with_model(
    model_or_handle: Any,
    model_inputs: Mapping[str, Any],
    *,
    fallback_device: Any = None,
    metadata_keys: Optional[Iterable[str]] = None,
) -> Any:
    """Run a real model or shared handle generation call safely."""
    session_factory = getattr(model_or_handle, "session", None)
    if callable(session_factory):
        session_context = session_factory()
        if not (
            hasattr(session_context, "__enter__")
            and hasattr(session_context, "__exit__")
        ):
            raise TypeError("model session() must return a context manager")
        with session_context as session:
            runtime_model = session.model
            prepared = prepare_generation_inputs(
                model_inputs,
                model=runtime_model,
                fallback_device=fallback_device,
                metadata_keys=metadata_keys,
            )
            return runtime_model.generate(**prepared)

    prepared = prepare_generation_inputs(
        model_inputs,
        model=model_or_handle,
        fallback_device=fallback_device,
        metadata_keys=metadata_keys,
    )
    return model_or_handle.generate(**prepared)
