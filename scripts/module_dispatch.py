"""Dispatch unified commands to team-owned module scripts."""

from __future__ import annotations

from importlib import import_module, invalidate_caches
from pathlib import Path
from typing import List, Optional, Sequence
import inspect
import sys

from modules import MODULE_SPECS


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DispatchError(RuntimeError):
    """Raised when a module command cannot be dispatched."""


def module_script_path(module_name: str, action: str) -> Path:
    """Return the expected team-owned script path."""
    if module_name not in MODULE_SPECS:
        raise DispatchError(f"Unknown module '{module_name}'")
    if action not in {"train", "evaluate"}:
        raise DispatchError(f"Unsupported module action '{action}'")
    return (
        PROJECT_ROOT
        / "modules"
        / module_name
        / "scripts"
        / f"{action}.py"
    )


def run_module_script(
    module_name: str,
    action: str,
    arguments: Optional[Sequence[str]] = None,
) -> int:
    """
    Import and execute a module's ``main`` function.

    Module scripts should expose ``main(argv=None)``. A legacy zero-argument
    ``main()`` is also supported by temporarily setting ``sys.argv``.
    """
    path = module_script_path(module_name, action)
    if not path.is_file():
        raise DispatchError(
            f"{action} script not found for '{module_name}': {path}"
        )

    invalidate_caches()
    try:
        imported = import_module(
            f"modules.{module_name}.scripts.{action}"
        )
    except Exception as error:
        raise DispatchError(
            f"Cannot import {action} script for '{module_name}': {error}"
        ) from error
    main = getattr(imported, "main", None)
    if not callable(main):
        raise DispatchError(
            f"{path} is not implemented: expected main(argv=None)"
        )

    argv: List[str] = list(arguments or [])
    signature = inspect.signature(main)
    if not signature.parameters:
        previous_argv = sys.argv
        try:
            sys.argv = [str(path), *argv]
            result = main()
        finally:
            sys.argv = previous_argv
    else:
        result = main(argv)
    return int(result) if result is not None else 0
