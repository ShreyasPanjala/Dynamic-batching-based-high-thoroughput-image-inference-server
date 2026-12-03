from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

import uvicorn

from dbserve.config import load_settings


def serve() -> None:
    """CLI entrypoint for launching the dbserve inference server."""
    parser = argparse.ArgumentParser(description="Run Dynamic Batching Inference Server")
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    parser.add_argument("--host", default=None, help="Bind host")
    parser.add_argument("--port", type=int, default=None, help="Bind port")
    args = parser.parse_args()

    overrides: dict[str, object] = {}
    if args.host is not None:
        overrides["host"] = args.host
    if args.port is not None:
        overrides["port"] = args.port

    cfg = load_settings(config_path=args.config, **overrides)
    if args.config:
        import os

        os.environ["CONFIG_PATH"] = args.config

    uvicorn.run(
        "dbserve.app:app",
        host=cfg.host,
        port=cfg.port,
        workers=1,
    )


def bench() -> None:
    """CLI entrypoint forwarding to benchmarks/benchmark.py or benchmarks/loadgen.py."""
    root = Path(__file__).resolve().parents[2]
    loadgen_path = root / "benchmarks" / "loadgen.py"
    legacy_bench = root / "benchmarks" / "benchmark.py"
    target = loadgen_path if loadgen_path.exists() else legacy_bench
    if not target.exists():
        print("Benchmark script not found in benchmarks/", file=sys.stderr)
        sys.exit(1)
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")
