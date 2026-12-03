"""Backward-compatible shim for `uvicorn src.app:app` and `from src.app import app`."""

from dbserve.app import app, create_app

__all__ = ["app", "create_app"]
