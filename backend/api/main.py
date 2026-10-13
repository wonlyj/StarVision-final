"""ASGI entry point used by Uvicorn."""

from backend.api.app import create_app
from backend.config import BackendSettings


settings = BackendSettings.from_environment()
app = create_app(settings.database_path, settings=settings)
