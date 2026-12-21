from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Header, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from dbserve import __version__
from dbserve.config import Settings, load_settings
from dbserve.logging import configure_logging
from dbserve.metrics import E2E_LATENCY_MS, REQUESTS_TOTAL, render_prometheus_metrics
from dbserve.models.runner import ImageModel
from dbserve.preprocess import Preprocessor
from dbserve.scheduling.engine import Scheduler
from dbserve.schemas import (
    BatchPredictResponse,
    ErrorResponse,
    HealthResponse,
    PredictResponse,
    StatsResponse,
)


def _validate_upload_metadata(file: UploadFile) -> None:
    """Reject obviously invalid content-types early while allowing standard image uploads."""
    ctype = (file.content_type or "").lower()
    if ctype and not (ctype.startswith("image/") or ctype == "application/octet-stream"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{ctype}'. Expected an image upload.",
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or load_settings()
    logger = configure_logging(cfg.log_level, cfg.json_logs)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        model = ImageModel(
            model_name=cfg.model_name,
            device=cfg.device,
            precision=cfg.precision,
            channels_last=cfg.channels_last,
            pinned_memory=cfg.pinned_memory,
            torch_compile=cfg.torch_compile,
            max_batch_size=cfg.max_batch_size,
            top_k=cfg.top_k,
            warmup=cfg.warmup_batches,
        )
        preprocessor = Preprocessor(
            workers=cfg.preprocess_workers,
            resize_size=model.spec.resize_size,
            crop_size=model.spec.crop_size,
        )
        scheduler = Scheduler(
            model=model,
            mode=cfg.mode,
            fixed_size=cfg.fixed_batch_size,
            max_batch=cfg.max_batch_size,
            max_wait_ms=cfg.max_wait_ms,
            max_queue=cfg.max_queue_size,
            slo_ms=cfg.slo_ms,
            slo_safety_margin_ms=cfg.slo_safety_margin_ms,
            profile_path=cfg.profile_path,
        )
        application.state.settings = cfg
        application.state.preprocessor = preprocessor
        application.state.scheduler = scheduler
        await scheduler.start()
        try:
            yield
        finally:
            await scheduler.stop()
            preprocessor.close()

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

    if cfg.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["X-Request-ID", "Retry-After"],
        )

    web_dir = Path(__file__).resolve().parents[2] / "web"
    if web_dir.is_dir():

        @application.get("/ui", include_in_schema=False)
        async def ui_redirect() -> RedirectResponse:
            return RedirectResponse(url="/ui/")

        application.mount("/ui", StaticFiles(directory=str(web_dir), html=True), name="web_ui")

    @application.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        REQUESTS_TOTAL.labels(endpoint=request.url.path, status=str(exc.status_code)).inc()
        logger.warning(
            "Request failed",
            extra={
                "request_id": req_id,
                "endpoint": request.url.path,
                "status_code": exc.status_code,
            },
        )
        body = ErrorResponse(
            detail=str(exc.detail),
            code=f"HTTP_{exc.status_code}",
            request_id=req_id,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=body.model_dump(),
            headers=exc.headers,
        )

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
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
    async def get_config() -> dict[str, Any]:
        active_cfg: Settings = getattr(application.state, "settings", cfg)
        return active_cfg.model_dump()

    @application.get("/stats", response_model=StatsResponse)
    async def stats() -> StatsResponse:
        s: Scheduler = application.state.scheduler
        return StatsResponse(
            mode=s.mode,
            model_name=getattr(s.model, "model_name", cfg.model_name),
            processed=s.total,
            batches=s.batches,
            batch_histogram=s.batch_hist,
            queued=s.queue.qsize(),
            shed_total=s.shed_total,
            timeout_total=s.timeout_total,
            cancelled_total=s.cancelled_total,
            ewma_arrival_rps=round(s.ewma_arrival_rps, 2),
            ewma_gpu_ms=round(s.ewma_gpu_ms, 3),
        )

    @application.get("/events")
    async def events(request: Request) -> StreamingResponse:
        """Stream real-time scheduler telemetry over Server-Sent Events (SSE)."""

        async def event_stream() -> AsyncIterator[str]:
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    s: Scheduler = application.state.scheduler
                    payload: dict[str, Any] = {
                        "mode": s.mode,
                        "model_name": getattr(s.model, "model_name", cfg.model_name),
                        "device": str(s.model.device),
                        "precision": getattr(s.model, "precision", cfg.precision),
                        "processed": s.total,
                        "batches": s.batches,
                        "batch_histogram": s.batch_hist,
                        "queued": s.queue.qsize(),
                        "shed_total": s.shed_total,
                        "timeout_total": s.timeout_total,
                        "cancelled_total": s.cancelled_total,
                        "ewma_arrival_rps": round(s.ewma_arrival_rps, 2),
                        "ewma_gpu_ms": round(s.ewma_gpu_ms, 3),
                        "ts_ms": round(time.time() * 1000.0, 1),
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                    await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/metrics")
    async def metrics() -> Response:
        scheduler: Scheduler | None = getattr(application.state, "scheduler", None)
        qdepth = scheduler.queue.qsize() if scheduler is not None else 0
        payload, media_type = render_prometheus_metrics(
            qdepth,
            poll_gpu=cfg.enable_gpu_metrics,
        )
        return Response(content=payload, media_type=media_type)

    @application.post("/predict", response_model=PredictResponse)
    async def predict(
        request: Request,
        response: Response,
        file: UploadFile = File(...),  # noqa: B008
        x_request_id: str | None = Header(default=None),
        x_deadline_ms: float | None = Header(default=None),
    ) -> dict[str, Any]:
        req_id = x_request_id or uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        response.headers["X-Request-ID"] = req_id

        _validate_upload_metadata(file)
        content = await file.read()
        if len(content) > cfg.max_content_length_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Image too large (max {cfg.max_content_length_mb} MB)",
            )

        preprocessor: Preprocessor = application.state.preprocessor
        t_prep0 = time.perf_counter()
        try:
            tensor = await preprocessor.preprocess(content)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid image") from exc
        preprocess_ms = (time.perf_counter() - t_prep0) * 1000.0

        if await request.is_disconnected():
            raise HTTPException(status_code=499, detail="Client disconnected")

        scheduler: Scheduler = application.state.scheduler
        try:
            result = await scheduler.submit(
                tensor,
                preprocess_ms=preprocess_ms,
                request_id=req_id,
                timeout_ms=cfg.request_timeout_ms,
                deadline_ms=x_deadline_ms,
            )
            REQUESTS_TOTAL.labels(endpoint="/predict", status="200").inc()
            E2E_LATENCY_MS.observe(float(result["server_total_ms"]))
            logger.info(
                "Inference completed",
                extra={
                    "request_id": req_id,
                    "endpoint": "/predict",
                    "status_code": 200,
                    "mode": scheduler.mode,
                    "batch_size": result["batch_size"],
                    "latency_ms": result["server_total_ms"],
                    "gpu_ms": result["gpu_batch_ms"],
                },
            )
            return result
        except asyncio.QueueFull as exc:
            raise HTTPException(
                status_code=503,
                detail="Queue full",
                headers={"Retry-After": "1"},
            ) from exc
        except TimeoutError as exc:
            raise HTTPException(
                status_code=504,
                detail=f"Request timed out after {cfg.request_timeout_ms} ms",
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=503,
                detail=str(exc),
                headers={"Retry-After": "1"},
            ) from exc

    @application.post("/predict/batch", response_model=BatchPredictResponse)
    async def predict_batch(
        request: Request,
        response: Response,
        files: list[UploadFile] = File(...),  # noqa: B008
        x_request_id: str | None = Header(default=None),
    ) -> BatchPredictResponse:
        """Explicit client-side batching endpoint for direct comparison with server dynamic batching."""
        req_id = x_request_id or uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        response.headers["X-Request-ID"] = req_id

        if not files:
            raise HTTPException(status_code=400, detail="No files provided")
        if len(files) > cfg.max_batch_size:
            raise HTTPException(
                status_code=400,
                detail=f"Batch size {len(files)} exceeds max_batch_size={cfg.max_batch_size}",
            )

        contents: list[bytes] = []
        for f in files:
            _validate_upload_metadata(f)
            data = await f.read()
            if len(data) > cfg.max_content_length_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Image too large (max {cfg.max_content_length_mb} MB)",
                )
            contents.append(data)

        t_total0 = time.perf_counter()
        preprocessor: Preprocessor = application.state.preprocessor
        t_prep0 = time.perf_counter()
        try:
            tensors = await preprocessor.preprocess_many(contents)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid image in batch") from exc
        preprocess_ms = (time.perf_counter() - t_prep0) * 1000.0

        scheduler: Scheduler = application.state.scheduler
        loop = asyncio.get_running_loop()
        preds, timings = await loop.run_in_executor(
            scheduler.executor,
            scheduler.model.infer_timed,
            tensors,
        )
        server_total_ms = (time.perf_counter() - t_total0) * 1000.0
        batch_len = len(preds)
        items = [
            PredictResponse(
                **p,
                batch_size=batch_len,
                preprocess_ms=round(preprocess_ms, 3),
                queue_ms=0.0,
                h2d_ms=timings["h2d_ms"],
                gpu_batch_ms=timings["gpu_ms"],
                postprocess_ms=timings["postprocess_ms"],
                server_batch_ms=timings["server_batch_ms"],
                server_total_ms=round(server_total_ms, 3),
                request_id=req_id,
            )
            for p in preds
        ]
        return BatchPredictResponse(
            results=items,
            count=batch_len,
            batch_size=batch_len,
            preprocess_ms=round(preprocess_ms, 3),
            gpu_batch_ms=timings["gpu_ms"],
            server_total_ms=round(server_total_ms, 3),
        )

    return application


app = create_app()
