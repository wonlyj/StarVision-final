"""Opt-in, bounded, local development traces. Never read authentication data."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import stat


TRACE_DIR = Path(__file__).resolve().parent / "validation"
MAX_TRACE_BYTES = 8 * 1024 * 1024
# Leave room for a full 100-question development run and evaluator retries.
MAX_TRACE_ROWS = 256
logger = logging.getLogger(__name__)


def capture_inference(request, answer, module: str, grounding=None, change_region=None) -> None:
    """Enable via validation/diagnostics.enabled; failures never change answers."""
    marker = TRACE_DIR / "diagnostics.enabled"
    target = TRACE_DIR / "private-inference-traces.jsonl"
    try:
        if not marker.is_file() or marker.is_symlink() or TRACE_DIR.is_symlink():
            return
        if target.is_symlink():
            raise OSError("unsafe trace path")
        if target.exists():
            if not target.is_file():
                raise OSError("unsafe trace file")
            if target.stat().st_size >= MAX_TRACE_BYTES:
                return
            with target.open("rb") as stream:
                if sum(1 for _ in stream) >= MAX_TRACE_ROWS:
                    return
        row = {
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "request_id": request.request_id, "item_id": request.item_id,
            "question": request.question,
            "answer_type": request.answer_type,
            "response_constraint": request.response_constraint.model_dump(exclude_none=True),
            "choices": request.choices,
            "images": [image.model_dump() for image in request.images],
            "image_width": request.image_width, "image_height": request.image_height,
            "module": module, "answer": answer, "grounding": grounding,
            "change_region": change_region,
        }
        payload = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        descriptor = os.open(target, flags, 0o600)
        with os.fdopen(descriptor, "ab") as stream:
            status = os.fstat(stream.fileno())
            if not stat.S_ISREG(status.st_mode):
                raise OSError("unsafe trace file")
            if hasattr(os, "fchmod"):
                os.fchmod(stream.fileno(), 0o600)
            if status.st_size + len(payload) <= MAX_TRACE_BYTES:
                stream.write(payload)
    except (OSError, ValueError, TypeError):
        # No exception text: it may include private filesystem paths or data.
        logger.warning("development_trace_unavailable; prediction unchanged")
