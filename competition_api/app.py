"""FastAPI transport with one serialized GPU execution thread."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import hmac
import json
import logging
from pathlib import Path
from threading import Lock
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from competition_api.assets import AssetStore
from competition_api.protocol import APIError, MAX_BODY, PredictRequest, VERSION, normalize_answer

logger = logging.getLogger(__name__)


def create_app(package: Path, config_path: Path, token: str, *, timeout_seconds: float = 110, predictor_factory=None) -> FastAPI:
    if len(token) < 32:
        raise ValueError("MODEL_API_KEY must contain at least 32 characters")
    if not 0 < timeout_seconds < 120:
        raise ValueError("inference timeout must be below evaluator's 120 seconds")

    @asynccontextmanager
    async def lifespan(app):
        assets = AssetStore(package)
        assets.verify_all()
        if predictor_factory is None:
            from competition_api.model import StarVisionPredictor
            factory = StarVisionPredictor
        else:
            factory = predictor_factory  # dependency injection for synthetic tests only
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="starvision-gpu")
        try:
            predictor = await asyncio.get_running_loop().run_in_executor(pool, factory, config_path)
            app.state.assets = assets
            app.state.predictor = predictor
            app.state.pool = pool
            app.state.slot = Lock()
            app.state.healthy = True
            yield
        finally:
            if hasattr(app.state, "predictor"):
                await asyncio.get_running_loop().run_in_executor(pool, app.state.predictor.close)
            pool.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(title="StarVision competition API", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def authorized(request):
        actual = request.headers.get("authorization", "").encode("utf-8")
        if not hmac.compare_digest(actual, ("Bearer " + token).encode("utf-8")):
            raise APIError(401, "unauthorized")

    def ready():
        return bool(app.state.healthy and app.state.predictor.ready)

    @app.exception_handler(APIError)
    async def protocol_error(_request, exc):
        return JSONResponse({"error": exc.code}, status_code=exc.status, headers={"Cache-Control": "no-store"})

    @app.get("/healthz")
    async def health(request: Request):
        authorized(request)
        if not ready():
            raise APIError(503, "model_not_ready")
        return JSONResponse({"status": "ready", "protocol_version": VERSION, "dataset_id": app.state.assets.dataset_id}, headers={"Cache-Control": "no-store"})

    def infer(body):
        started = time.perf_counter()
        try:
            paths = [app.state.assets.verified_path(ref) for ref in body.images]
            answer = normalize_answer(app.state.predictor.predict(body, paths), body)
            logger.info("prediction completed seconds=%.3f", time.perf_counter() - started)
            return {"protocol_version": VERSION, "request_id": body.request_id, "item_id": body.item_id, "answer": answer}
        except APIError:
            raise
        except Exception as exc:
            # Do not log prompts, identifiers, file paths, secrets, or tracebacks.
            logger.error("prediction failed exception_type=%s", type(exc).__name__)
            if isinstance(exc, RuntimeError):
                app.state.healthy = False
            raise APIError(500, "inference_failed") from None

    @app.post("/v1/predict")
    async def predict(request: Request):
        authorized(request)
        if not ready():
            raise APIError(503, "model_not_ready")
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
            raise APIError(415, "json_required")
        data = bytearray()
        async for block in request.stream():
            data.extend(block)
            if len(data) > MAX_BODY:
                raise APIError(413, "request_too_large")
        try:
            def reject_constant(_):
                raise ValueError("non-finite JSON number")
            body = PredictRequest.model_validate(json.loads(data, parse_constant=reject_constant))
        except (ValidationError, ValueError, UnicodeDecodeError):
            raise APIError(400, "invalid_request") from None
        if not app.state.slot.acquire(blocking=False):
            raise APIError(503, "model_busy")
        try:
            future = app.state.pool.submit(infer, body)
        except Exception:
            app.state.slot.release()
            raise
        # Release when GPU work finishes, never merely when HTTP times out.
        future.add_done_callback(lambda _future: app.state.slot.release())
        wrapped = asyncio.wrap_future(future)
        # Consume exceptions if the caller disconnects/times out before completion.
        wrapped.add_done_callback(lambda finished: None if finished.cancelled() else finished.exception())
        try:
            result = await asyncio.wait_for(asyncio.shield(wrapped), timeout_seconds)
        except asyncio.TimeoutError:
            app.state.healthy = False
            logger.error("prediction timed out; service restart required")
            raise APIError(504, "inference_timeout") from None
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    return app
