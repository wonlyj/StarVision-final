"""StarVision single-GPU Worker command-line entry point."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Optional, Sequence

from backend.application.resource_services import AssetService, ArtifactService
from backend.config import BackendSettings
from backend.infrastructure.sqlite_store import SQLiteStore
from backend.worker.fake_executor import FakeTaskExecutor
from backend.worker.real_executor import StarVisionAgentExecutor
from backend.worker.result_adapter import ResultAdapter
from backend.worker.task_worker import TaskWorker


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the durable Worker in real or explicitly marked fake mode."""
    settings = BackendSettings.from_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=settings.database_path)
    parser.add_argument("--storage-root", type=Path, default=settings.storage_root)
    parser.add_argument(
        "--mode",
        choices=("real", "fake"),
        default=os.environ.get("STARVISION_WORKER_MODE", "real"),
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=0.25)
    args = parser.parse_args(argv)

    database_path = args.database.resolve()
    store = SQLiteStore(database_path)
    store.initialize()
    storage_root = args.storage_root.resolve()
    asset_service = AssetService(store, storage_root)
    artifact_service = ArtifactService(store, storage_root)
    result_adapter = ResultAdapter(artifact_service)
    executor = (
        FakeTaskExecutor(result_adapter)
        if args.mode == "fake"
        else StarVisionAgentExecutor(result_adapter, args.config)
    )
    artifact_paths_verified = False
    if args.mode == "real":
        executor.validate_registration()
        artifact_paths_verified = True
    worker = TaskWorker(
        store,
        asset_service,
        executor,
        runtime_mode=args.mode,
        artifact_paths_verified=artifact_paths_verified,
        task_timeout_seconds=settings.task_timeout_seconds,
    )
    try:
        while True:
            handled = worker.run_once()
            if args.once:
                return 0
            if not handled:
                time.sleep(max(args.poll_seconds, 0.05))
    except KeyboardInterrupt:
        return 0
    finally:
        worker.mark_stopping()
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
