from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


def _default_preprocess_workers() -> int:
    cpu = os.cpu_count() or 2
    return min(4, max(1, cpu - 1))


def _flatten_yaml_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested YAML sections (server, batching, model, scheduling, observability) into Settings fields."""
    flat: dict[str, Any] = {}
    top_level_keys = {
        "host",
        "port",
        "workers",
        "mode",
        "fixed_batch_size",
        "max_batch_size",
        "max_wait_ms",
        "max_queue_size",
        "max_outstanding_requests",
        "max_preprocess_inflight",
        "enable_admission_control",
        "slo_ms",
        "slo_safety_margin_ms",
        "response_overhead_ms",
        "request_timeout_ms",
        "profile_path",
        "strict_profile",
        "goodput_use_e2e_estimate",
        "goodput_use_adaptive_batch",
        "goodput_use_online_correction",
        "goodput_use_edf",
        "goodput_use_online_curve",
        "goodput_use_clock_regime",
        "goodput_use_exploration",
        "goodput_uncertainty_z",
        "model_name",
        "device",
        "precision",
        "channels_last",
        "pinned_memory",
        "torch_compile",
        "top_k",
        "max_content_length_mb",
        "preprocess_workers",
        "warmup_batches",
        "log_level",
        "json_logs",
        "enable_gpu_metrics",
        "cors_origins",
    }
    for k, v in raw.items():
        if k in top_level_keys and not isinstance(v, dict):
            flat[k] = v
        elif isinstance(v, dict):
            for sub_k, sub_v in v.items():
                if k == "model" and sub_k == "name":
                    flat["model_name"] = sub_v
                else:
                    flat[sub_k] = sub_v
    return flat


class YamlConfigSettingsSource(PydanticBaseSettingsSource):
    """Loads settings from the YAML file specified by CONFIG_PATH or init kwarg."""

    def __init__(self, settings_cls: type[BaseSettings], config_path: str | None = None) -> None:
        super().__init__(settings_cls)
        self._config_path = config_path

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        # Not used directly because __call__ returns the full dict
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        path_str = self._config_path or os.getenv("CONFIG_PATH")
        if not path_str:
            return {}
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"CONFIG_PATH file not found: {path}")
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"Failed to parse YAML config at {path}: {exc}") from exc
        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            raise ValueError(f"YAML config at {path} must be a mapping at top level.")
        return _flatten_yaml_config(loaded)


class LegacyEnvSettingsSource(PydanticBaseSettingsSource):
    """Supports flat environment variable names from v0.1 alongside DBSERVE_* env vars."""

    LEGACY_MAP: dict[str, str] = {
        "BATCH_MODE": "mode",
        "FIXED_BATCH_SIZE": "fixed_batch_size",
        "MAX_BATCH_SIZE": "max_batch_size",
        "MAX_WAIT_MS": "max_wait_ms",
        "MAX_QUEUE_SIZE": "max_queue_size",
        "MAX_OUTSTANDING_REQUESTS": "max_outstanding_requests",
        "MAX_PREPROCESS_INFLIGHT": "max_preprocess_inflight",
        "ENABLE_ADMISSION_CONTROL": "enable_admission_control",
        "SLO_MS": "slo_ms",
        "SLO_SAFETY_MARGIN_MS": "slo_safety_margin_ms",
        "RESPONSE_OVERHEAD_MS": "response_overhead_ms",
        "REQUEST_TIMEOUT_MS": "request_timeout_ms",
        "PROFILE_PATH": "profile_path",
        "STRICT_PROFILE": "strict_profile",
        "GOODPUT_USE_E2E_ESTIMATE": "goodput_use_e2e_estimate",
        "GOODPUT_USE_ADAPTIVE_BATCH": "goodput_use_adaptive_batch",
        "GOODPUT_USE_ONLINE_CORRECTION": "goodput_use_online_correction",
        "GOODPUT_USE_EDF": "goodput_use_edf",
        "GOODPUT_USE_ONLINE_CURVE": "goodput_use_online_curve",
        "GOODPUT_USE_CLOCK_REGIME": "goodput_use_clock_regime",
        "GOODPUT_USE_EXPLORATION": "goodput_use_exploration",
        "GOODPUT_UNCERTAINTY_Z": "goodput_uncertainty_z",
        "MODEL_NAME": "model_name",
        "DEVICE": "device",
        "PRECISION": "precision",
        "PREPROCESS_WORKERS": "preprocess_workers",
        "TORCH_COMPILE": "torch_compile",
        "TOP_K": "top_k",
        "LOG_LEVEL": "log_level",
        "JSON_LOGS": "json_logs",
    }

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for env_key, field_name in self.LEGACY_MAP.items():
            val = os.getenv(env_key)
            if val is not None and val != "":
                out[field_name] = val
        max_bytes = os.getenv("MAX_CONTENT_LENGTH")
        if max_bytes is not None and max_bytes != "":
            out["max_content_length_mb"] = max(1, int(max_bytes) // (1024 * 1024))
        return out


class Settings(BaseSettings):
    """Validated runtime configuration for dbserve.

    Precedence order (highest to lowest):
      1. Explicit constructor arguments
      2. DBSERVE_* environment variables
      3. Legacy flat environment variables (BATCH_MODE, MAX_BATCH_SIZE, etc.)
      4. YAML file referenced by CONFIG_PATH
      5. Field defaults
    """

    model_config = SettingsConfigDict(
        env_prefix="DBSERVE_",
        extra="ignore",
        case_sensitive=False,
    )

    config_path: str | None = Field(default=None, description="Optional YAML config path")

    # Server
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000, ge=1, le=65535)
    workers: int = Field(default=1, ge=1, le=16)

    # Batching & Scheduling
    mode: Literal["none", "fixed", "adaptive", "slo_aware", "goodput_aware"] = Field(default="none")
    fixed_batch_size: int = Field(default=8, ge=1, le=256)
    max_batch_size: int = Field(default=16, ge=1, le=256)
    max_wait_ms: float = Field(default=20.0, ge=0.0, le=60000.0)
    max_queue_size: int = Field(default=512, ge=1, le=100000)
    max_outstanding_requests: int = Field(default=0, ge=0, le=200000)
    max_preprocess_inflight: int = Field(default=0, ge=0, le=4096)
    enable_admission_control: bool = Field(default=True)
    slo_ms: float = Field(default=50.0, gt=0.0, le=60000.0)
    slo_safety_margin_ms: float = Field(default=2.0, ge=0.0, le=1000.0)
    response_overhead_ms: float = Field(default=2.0, ge=0.0, le=1000.0)
    request_timeout_ms: float = Field(default=5000.0, gt=0.0, le=300000.0)
    profile_path: str | None = Field(default=None)
    strict_profile: bool = Field(default=False)
    goodput_use_e2e_estimate: bool = Field(default=True)
    goodput_use_adaptive_batch: bool = Field(default=True)
    goodput_use_online_correction: bool = Field(default=True)
    goodput_use_edf: bool = Field(default=True)
    goodput_use_online_curve: bool = Field(default=False)
    goodput_use_clock_regime: bool = Field(default=False)
    goodput_use_exploration: bool = Field(default=False)
    goodput_uncertainty_z: float = Field(default=0.0, ge=0.0, le=5.0)

    # Model & Execution
    model_name: Literal["resnet18", "resnet50", "vit_b_16"] = Field(default="resnet18")
    device: str | None = Field(default=None)
    precision: Literal["fp32", "fp16", "bf16"] = Field(default="fp32")
    channels_last: bool = Field(default=True)
    pinned_memory: bool = Field(default=True)
    torch_compile: bool = Field(default=False)
    top_k: int = Field(default=1, ge=1, le=10)
    max_content_length_mb: int = Field(default=10, ge=1, le=100)
    preprocess_workers: int = Field(default_factory=_default_preprocess_workers, ge=0, le=32)
    warmup_batches: bool = Field(default=True)

    # Observability
    log_level: str = Field(default="INFO")
    json_logs: bool = Field(default=True)
    enable_gpu_metrics: bool = Field(default=True)
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:5500",
            "http://localhost:5500",
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://127.0.0.1:3000",
            "http://localhost:3000",
        ]
    )

    @field_validator("device")
    @classmethod
    def _validate_device(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        if not (v == "cpu" or v.startswith("cuda")):
            raise ValueError(f"Unsupported device '{v}'; expected 'cpu' or 'cuda[:idx]'.")
        return v

    @property
    def max_content_length_bytes(self) -> int:
        return self.max_content_length_mb * 1024 * 1024

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        init_kwargs = getattr(init_settings, "init_kwargs", {})
        cfg_path = init_kwargs.get("config_path") if isinstance(init_kwargs, dict) else None
        return (
            init_settings,
            env_settings,
            LegacyEnvSettingsSource(settings_cls),
            YamlConfigSettingsSource(settings_cls, config_path=cfg_path),
            dotenv_settings,
            file_secret_settings,
        )


def load_settings(config_path: str | None = None, **overrides: Any) -> Settings:
    """Load and validate application settings."""
    if config_path is not None:
        overrides["config_path"] = config_path
    return Settings(**overrides)
