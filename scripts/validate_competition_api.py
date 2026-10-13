"""Exercise real weights with synthetic questions; never submit official runs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import secrets
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/competition-api.yaml")
    parser.add_argument("--output", required=True, type=Path, help="new JSON report, without prompts, answers, or credentials")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new path to preserve earlier evidence")
    from fastapi.testclient import TestClient
    from PIL import Image
    import torch
    from competition_api.app import create_app
    from competition_api.assets import AssetStore

    assets = AssetStore(args.package)
    entries = sorted(assets.entries.values(), key=lambda entry: entry["size"])[:2]
    refs = [{k: entry[k] for k in ("asset_id", "sha256", "mime_type")} for entry in entries]
    key = secrets.token_urlsafe(32)
    headers = {"Authorization": "Bearer " + key}
    summary = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "synthetic_questions_only": True, "official_score": None,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "bitsandbytes", "fastapi")},
        "cases": [],
    }
    app = create_app(args.package, args.config, key)
    started = time.perf_counter()
    with TestClient(app) as client:
        summary["startup_seconds"] = round(time.perf_counter() - started, 3)
        summary["health"] = client.get("/healthz", headers=headers).json()
        cases = [
            ("enum", "Is there a building in the image?", {"values": ["Yes", "No"], "case_insensitive": True}, refs[:1]),
            ("single_choice", "Which option best describes the image?", {"values": ["A", "B"]}, refs[:1]),
            ("integer", "How many buildings are visible?", {"minimum": 0}, refs[:1]),
            ("short_text", "Briefly name the main object visible.", {}, refs[:1]),
            ("bbox", "The object in the center of the image", {"coordinate_format": "pixel_xyxy", "length": 4}, refs[:1]),
        ]
        if len(refs) == 2:
            cases.extend([
                ("short_text", "Describe the changes from the first image to the second.", {}, refs),
                ("enum", "Which region changed most between the images?", {"values": ["top_left", "top_right", "bottom_left", "bottom_right", "center", "none"], "question_form": "change_region"}, refs),
            ])
        for i, (kind, question, extras, images) in enumerate(cases):
            body = {"protocol_version": "2.0", "request_id": f"synthetic:{i}", "item_id": f"SYNTHETIC_{i}", "question": question, "images": images, "response_constraint": {"type": kind, **extras}, "answer_type": "bbox" if kind == "bbox" else "short_text"}
            if extras.get("question_form") == "change_region":
                body["answer_type"] = "region_label"
            if kind == "single_choice":
                body["choices"] = {"A": "There is a building.", "B": "There is no building."}
            if kind == "bbox":
                with Image.open(assets.asset_dir / images[0]["asset_id"]) as image:
                    body["image_width"], body["image_height"] = image.size
            before = time.perf_counter()
            response = client.post("/v1/predict", json=body, headers=headers)
            item = {"type": kind, "images": len(images), "http_status": response.status_code, "seconds": round(time.perf_counter() - before, 3), "answer_json_type": type(response.json().get("answer")).__name__}
            if response.status_code != 200:
                item["error"] = response.json().get("error")
            summary["cases"].append(item)
            print(json.dumps(item), flush=True)
        summary["gpu"] = torch.cuda.get_device_name(0)
        summary["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        summary["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        summary["base_load_count"] = app.state.predictor.runtime.snapshot()["load_count"]
    summary["passed"] = all(item["http_status"] == 200 for item in summary["cases"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("REAL_SYNTHETIC_CHECK", "PASSED" if summary["passed"] else "FAILED")
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
