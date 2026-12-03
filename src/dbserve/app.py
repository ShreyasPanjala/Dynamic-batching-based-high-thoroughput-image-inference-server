from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile

from dbserve import __version__
from dbserve.config import Settings, load_settings
from dbserve.models.runner import ImageModel
from dbserve.scheduling.engine import Scheduler
from dbserve.schemas import HealthResponse, StatsResponse


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or load_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        model = ImageModel(device=cfg.device, warmup=cfg.warmup_batches)
        scheduler = Scheduler(
            model=model,
            mode=cfg.mode,
            fixed_size=cfg.fixed_batch_size,
            max_batch=cfg.max_batch_size,
            max_wait_ms=cfg.max_wait_ms,
            max_queue=cfg.max_queue_size,
        )
        application.state.settings = cfg
        application.state.scheduler = scheduler
        await scheduler.start()
        try:
            yield
        finally:
            await scheduler.stop()

    application = FastAPI(
        title="Dynamic Batching-Based High-Throughput Image Inference Server",
        description=(
            "Academic and ML systems project comparing sequential, fixed, adaptive, "
            "and SLO-aware dynamic batching on GPU."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    application.state.settings = cfg

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        scheduler: Scheduler | None = getattr(application.state, "scheduler", None)
        if scheduler is not None:
            mode = scheduler.mode
            model_name = getattr(scheduler.model, "model_name", cfg.model_name)
            device = str(scheduler.model.device)
            precision = getattr(scheduler.model, "precision", cfg.precision)
        else:
            mode = cfg.mode
            model_name = cfg.model_name
            device = cfg.device or "unknown"
            precision = cfg.precision
        return HealthResponse(
            status="ok",
            mode=mode,
            model_name=model_name,
            device=device,
            precision=precision,
        )

    @application.get("/config")
    def get_config() -> dict[str, Any]:
        active_cfg: Settings = getattr(application.state, "settings", cfg)
        return active_cfg.model_dump()

    @application.get("/stats", response_model=StatsResponse)
    def stats() -> StatsResponse:
        s: Scheduler = application.state.scheduler
        return StatsResponse(
            mode=s.mode,
            model_name=getattr(s.model, "model_name", cfg.model_name),
            processed=s.total,
            batches=s.batches,
            batch_histogram=s.batch_hist,
            queued=s.queue.qsize(),
        )

    @application.post("/predict")
    async def predict(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
        content = await file.read()
        if len(content) > cfg.max_content_length_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Image too large (max {cfg.max_content_length_mb} MB)",
            )
        try:
            tensor = await asyncio.to_thread(application.state.scheduler.model.prepare, content)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid image") from exc
        try:
            scheduler: Scheduler = application.state.scheduler
            return await scheduler.submit(tensor)
        except asyncio.QueueFull as exc:
            raise HTTPException(status_code=503, detail="Queue full") from exc

    return application


app = create_app()
