from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from dbserve.app import create_app
from dbserve.config import load_settings


def test_settings_defaults() -> None:
    cfg = load_settings()
    assert cfg.mode == "none"
    assert cfg.fixed_batch_size == 8
    assert cfg.max_batch_size == 16
    assert cfg.max_wait_ms == 20.0


def test_yaml_and_env_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    yaml_file = tmp_path / "cfg.yaml"
    yaml_file.write_text(
        """
batching:
  mode: fixed
  fixed_batch_size: 4
  max_batch_size: 12
  max_wait_ms: 15.0
model:
  name: resnet18
  device: cpu
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("CONFIG_PATH", str(yaml_file))
    cfg = load_settings()
    assert cfg.mode == "fixed"
    assert cfg.fixed_batch_size == 4
    assert cfg.max_batch_size == 12
    assert cfg.device == "cpu"

    # Env vars override YAML
    monkeypatch.setenv("BATCH_MODE", "adaptive")
    monkeypatch.setenv("DBSERVE_MAX_BATCH_SIZE", "32")
    cfg_override = load_settings()
    assert cfg_override.mode == "adaptive"
    assert cfg_override.max_batch_size == 32
    assert cfg_override.fixed_batch_size == 4


def test_invalid_ranges_fail_fast() -> None:
    with pytest.raises(ValidationError):
        load_settings(max_batch_size=0)
    with pytest.raises(ValidationError):
        load_settings(max_wait_ms=-1.0)
    with pytest.raises(ValidationError):
        load_settings(device="tpu:0")


def test_missing_config_path_fails_fast() -> None:
    with pytest.raises(FileNotFoundError):
        load_settings(config_path="nonexistent_config_12345.yaml")


def test_get_config_endpoint() -> None:
    cfg = load_settings(mode="fixed", device="cpu", warmup_batches=False)
    app = create_app(cfg)
    with TestClient(app) as client:
        resp = client.get("/config")
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "fixed"
        assert data["device"] == "cpu"
        assert data["max_batch_size"] == 16
