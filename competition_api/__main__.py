"""Run, verify, or check the standalone competition API."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys

from competition_api.assets import AssetStore
from competition_api.protocol import ImageReference, PredictRequest, VERSION, normalize_answer


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def model_key():
    token = os.environ.get("MODEL_API_KEY", "")
    if len(token) < 32:
        raise ValueError("Set MODEL_API_KEY to a team-owned random secret of at least 32 characters")
    return token


def check(origin: str, package: Path, all_types: bool):
    import httpx
    from PIL import Image

    origin = origin.rstrip("/")
    from urllib.parse import urlsplit
    url = urlsplit(origin)
    if url.scheme not in {"http", "https"} or not url.netloc or url.path or url.query or url.fragment or url.username or url.password:
        raise ValueError("origin must be scheme://hostname[:port] without paths or credentials")
    assets = AssetStore(package)
    entries = sorted(assets.entries.values(), key=lambda entry: entry["size"])
    refs = [ImageReference.model_validate({k: entry[k] for k in ("asset_id", "sha256", "mime_type")}) for entry in entries[:2]]
    cases = [("short_text", "Briefly name the main visible object.", {}, [refs[0]])]
    if all_types:
        cases.extend([
            ("enum", "Is there a building in the image?", {"values": ["Yes", "No"], "case_insensitive": True}, [refs[0]]),
            ("single_choice", "Which description best fits the image?", {"values": ["A", "B"]}, [refs[0]]),
            ("integer", "How many buildings are visible?", {"minimum": 0}, [refs[0]]),
            ("bbox", "Locate a visible object in the center of the image.", {"coordinate_format": "pixel_xyxy", "length": 4}, [refs[0]]),
        ])
        if len(refs) == 2:
            cases.append(("short_text", "Describe the changes from the first image to the second.", {}, refs))
            cases.append(("enum", "两幅影像中主要的建筑变化位于哪个区域？", {"values": ["left", "right", "top_left", "top_right", "bottom_left", "bottom_right", "center", "none"], "question_form": "change_region"}, refs))
        cases.append(("bbox", "请框出图像左上角的白色飞机。请只返回原图像素坐标 [x1,y1,x2,y2]。", {"coordinate_format": "pixel_xyxy", "length": 4}, [refs[0]]))
    # A global desktop proxy must not intercept the local readiness check.
    # Preserve configured proxies for public HTTPS/network-restricted labs.
    trust_env = url.hostname not in {"127.0.0.1", "localhost", "::1"}
    with httpx.Client(timeout=120, follow_redirects=False, trust_env=trust_env, headers={"Authorization": "Bearer " + model_key(), "Accept": "application/json"}) as client:
        health = client.get(origin + "/healthz")
        health.raise_for_status()
        expected = {"status": "ready", "protocol_version": VERSION, "dataset_id": assets.dataset_id}
        if not isinstance(health.json(), dict) or any(health.json().get(k) != v for k, v in expected.items()):
            raise ValueError("health response does not match protocol or dataset")
        print("HEALTH_OK")
        for index, (kind, question, extras, images) in enumerate(cases):
            body = {
                "protocol_version": VERSION, "request_id": f"local-check:{index}",
                "item_id": f"SYNTHETIC_{index}", "question": question,
                "images": [ref.model_dump() for ref in images],
                "response_constraint": {"type": kind, **extras},
                "answer_type": "bbox" if kind == "bbox" else "short_text",
            }
            if extras.get("question_form") == "change_region":
                body["answer_type"] = "region_label"
            if kind == "single_choice":
                body["choices"] = {"A": "There is a building.", "B": "There is no building."}
            if kind == "bbox":
                with Image.open(assets.verified_path(images[0])) as image:
                    body["image_width"], body["image_height"] = image.size
            response = client.post(origin + "/v1/predict", json=body)
            response.raise_for_status()
            if "application/json" not in response.headers.get("content-type", ""):
                raise ValueError("prediction must be JSON")
            result = response.json()
            if not isinstance(result, dict) or any(result.get(k) != body[k] for k in ("protocol_version", "request_id", "item_id")):
                raise ValueError("prediction identifier mismatch")
            normalize_answer(result.get("answer"), PredictRequest.model_validate(body))
            print(f"PREDICT_OK type={kind} images={len(images)}")
    print("Protocol checks passed. Synthetic questions have no official score.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="check every local asset SHA-256; no model inference")
    verify.add_argument("--package", required=True, type=Path)
    serve = commands.add_parser("serve", help="start one real model process; no frontend or visual-system backend")
    serve.add_argument("--package", required=True, type=Path)
    serve.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "competition-api.yaml")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=9001)
    serve.add_argument("--timeout", type=float, default=110)
    probe = commands.add_parser("check", help="synthetic HTTP/HTTPS handshake; does not submit to the website")
    probe.add_argument("--package", required=True, type=Path)
    probe.add_argument("--origin", required=True)
    probe.add_argument("--all-types", action="store_true")
    args = parser.parse_args()
    if args.command == "verify":
        assets = AssetStore(args.package)
        assets.verify_all()
        print(json.dumps({"verified": True, "dataset_id": assets.dataset_id, "asset_count": len(assets.entries)}))
    elif args.command == "check":
        check(args.origin, args.package, args.all_types)
    else:
        import uvicorn
        from competition_api.app import create_app
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
        app = create_app(args.package, args.config, model_key(), timeout_seconds=args.timeout)
        # More workers would duplicate the CUDA base and cannot share the lock.
        uvicorn.run(app, host=args.host, port=args.port, workers=1, access_log=False, timeout_keep_alive=5)


if __name__ == "__main__":
    main()
