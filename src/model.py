"""Backward-compatible shim for `from src.model import ImageModel`."""

from dbserve.models.runner import ImageModel

__all__ = ["ImageModel"]
