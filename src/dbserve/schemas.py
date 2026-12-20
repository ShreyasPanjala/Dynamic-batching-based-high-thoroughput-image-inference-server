from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PredictionItem(BaseModel):
    class_id: int
    label: str
    probability: float | None = None


class PredictResponse(BaseModel):
    class_id: int
    label: str
    top_k: list[PredictionItem] = Field(default_factory=list)
    batch_size: int
    preprocess_ms: float
    queue_ms: float
    h2d_ms: float
    gpu_batch_ms: float
    postprocess_ms: float
    server_batch_ms: float
    server_total_ms: float
    request_id: str | None = None


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    count: int
    batch_size: int
    preprocess_ms: float
    gpu_batch_ms: float
    server_total_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    mode: str
    model_name: str
    device: str
    precision: str


class StatsResponse(BaseModel):
    mode: str
    model_name: str
    processed: int
    batches: int
    batch_histogram: dict[int, int]
    queued: int
    shed_total: int = 0
    rejected_total: int = 0
    timeout_total: int = 0
    cancelled_total: int = 0
    deadline_met_total: int = 0
    deadline_missed_total: int = 0
    inflight: int = 0
    ewma_arrival_rps: float = 0.0
    ewma_gpu_ms: float = 0.0


class ErrorResponse(BaseModel):
    detail: str
    code: str
    request_id: str | None = None
