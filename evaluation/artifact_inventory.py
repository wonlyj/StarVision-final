"""Produce size, SHA256 and tensor-parameter evidence for controlled weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation.io import sha256_file, write_json


def tensor_count(path: Path, *, trust_pickle: bool = False) -> tuple[int | None, str]:
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors import safe_open

        total = 0
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                shape = handle.get_slice(key).get_shape()
                count = 1
                for dimension in shape:
                    count *= int(dimension)
                total += count
        return total, "safetensors metadata"
    if suffix in {".pth", ".pt", ".bin"}:
        import torch

        value = torch.load(path, map_location="cpu", weights_only=not trust_pickle)
        seen: set[int] = set()

        def visit(item: Any) -> int:
            if isinstance(item, torch.Tensor):
                pointer = item.untyped_storage().data_ptr()
                if pointer in seen:
                    return 0
                seen.add(pointer)
                return item.numel()
            if isinstance(item, dict):
                return sum(visit(child) for child in item.values())
            if isinstance(item, (list, tuple)):
                return sum(visit(child) for child in item)
            return 0

        method = "trusted torch pickle load" if trust_pickle else "torch weights_only load"
        return visit(value), method
    return None, "not a recognized tensor container"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--trust-pickle",
        action="store_true",
        help="Allow trusted local .pth/.pt/.bin checkpoints that cannot use weights_only=True",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    candidates = sorted({
        *root.glob("modules/*/weights/**/*"),
        *root.glob("models/Qwen2-VL-2B-Instruct/**/*"),
    })
    rows: list[dict[str, Any]] = []
    for path in candidates:
        if not path.is_file() or path.name == ".gitkeep":
            continue
        count = None
        method = "not attempted"
        error = None
        try:
            count, method = tensor_count(path, trust_pickle=bool(args.trust_pickle))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        rows.append({
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "tensor_parameters": count,
            "parameter_count_method": method,
            "parameter_count_error": error,
        })
    payload = {
        "schema_version": "starvision-artifact-inventory/v1",
        "root": "<STARVISION_ROOT>",
        "file_count": len(rows),
        "total_bytes": sum(row["bytes"] for row in rows),
        "total_tensor_parameters": sum(row["tensor_parameters"] or 0 for row in rows),
        "warning": "Total tensor parameters sums stored tensors across the base and all task artifacts; shared tensors and optimizer states are de-duplicated only within each torch file.",
        "files": rows,
    }
    write_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
