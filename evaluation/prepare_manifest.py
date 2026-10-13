"""Normalize active module/dataset manifests into the release evaluation schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
from typing import Any

from evaluation import TASKS
from evaluation.io import load_jsonl, write_jsonl


def _first(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        value = row.get(name)
        if value is not None and value != "":
            return value
    raise ValueError(f"none of the required fields are present: {names}")


def _path(value: Any, prefix: str | None) -> str:
    text = str(value).replace("\\", "/")
    if not prefix or Path(text).is_absolute() or text.startswith("datasets/"):
        return text
    return str(PurePosixPath(prefix) / text)


def adapt(task: str, row: dict[str, Any], *, prefix: str | None) -> dict[str, Any]:
    sample_id = str(_first(row, "id", "sample_id", "question_id", "image_id"))
    output: dict[str, Any] = {"id": sample_id}
    if task in {"change_detection", "change_captioning"}:
        inputs = {
            "image_t1": _path(_first(row, "image_t1", "image_before", "before_image", "image1"), prefix),
            "image_t2": _path(_first(row, "image_t2", "image_after", "after_image", "image2"), prefix),
        }
        output["inputs"] = inputs
        if task == "change_detection":
            output["mask"] = _path(_first(row, "mask", "mask_path", "label_path", "change_mask"), prefix)
        else:
            refs = _first(row, "references", "captions", "caption", "sentences")
            output["references"] = refs if isinstance(refs, list) else [str(refs)]
            if isinstance(row.get("semantic"), dict):
                output["semantic"] = row["semantic"]
        return output

    image = row.get("image")
    if image is None and isinstance(row.get("images"), list) and row["images"]:
        image = row["images"][0]
    inputs: dict[str, Any] = {"image": _path(image if image is not None else _first(row, "image_path"), prefix)}
    if task == "image_captioning":
        refs = _first(row, "references", "captions", "caption", "sentences")
        output.update({"inputs": inputs, "references": refs if isinstance(refs, list) else [str(refs)]})
        if isinstance(row.get("objects"), list):
            output["objects"] = row["objects"]
    elif task == "visual_grounding":
        inputs["referring_expression"] = str(_first(row, "referring_expression", "expression", "query", "text"))
        output.update({"inputs": inputs, "bbox": _first(row, "bbox", "box", "target_bbox")})
    elif task == "visual_qa":
        inputs["question"] = str(_first(row, "question", "query"))
        if row.get("question_type") is not None:
            inputs["question_type"] = str(row["question_type"])
        output.update({"inputs": inputs, "answer": _first(row, "answer", "gt_answer", "label"), "question_type": str(row.get("question_type", "unknown"))})
    elif task == "object_counting":
        inputs["object_type"] = str(_first(row, "object_type", "category", "class_name", "label"))
        output.update({"inputs": inputs, "count": int(_first(row, "count", "gt_count", "target_count"))})
        if row.get("benchmark"):
            output["benchmark"] = row["benchmark"]
        if row.get("choice") is not None:
            output["choice"] = row["choice"]
    elif task == "scene_classification":
        from modules.scene_classification.src.data import NWPU_CLASS_NAMES

        inputs["top_k"] = 1
        output.update({"inputs": inputs, "label_index": int(_first(row, "label_index", "class_index", "target")), "class_names": list(row.get("class_names") or NWPU_CLASS_NAMES)})
    elif task == "semantic_segmentation":
        output.update({"inputs": inputs, "mask": _path(_first(row, "mask", "mask_path", "label_path"), prefix)})
        if row.get("official_eroded_mask"):
            output["official_eroded_mask"] = _path(row["official_eroded_mask"], prefix)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--source", required=True, help="Active prepared JSONL, never a historical evaluation output")
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-prefix", help="Portable prefix such as datasets/VRSBench")
    args = parser.parse_args()
    rows = [adapt(args.task, row, prefix=args.data_prefix) for row in load_jsonl(args.source)]
    write_jsonl(args.output, rows)
    print(json.dumps({"task": args.task, "samples": len(rows), "output": str(Path(args.output).resolve())}, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

