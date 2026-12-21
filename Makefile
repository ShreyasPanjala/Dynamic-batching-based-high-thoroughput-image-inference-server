.PHONY: setup run test lint format typecheck profile bench-quick bench-full docker-build docker-up

PYTHON ?= python

setup:
	$(PYTHON) -m pip install -e ".[dev,bench]"

run:
	uvicorn dbserve.app:app --host 127.0.0.1 --port 8000 --workers 1

test:
	pytest --cov=dbserve --cov-report=term-missing

lint:
	ruff check src tests benchmarks
	ruff format --check src tests benchmarks

format:
	ruff check --fix src tests benchmarks
	ruff format src tests benchmarks

typecheck:
	mypy --strict src/dbserve

profile:
	$(PYTHON) benchmarks/profile_model.py

bench-quick:
	$(PYTHON) -m benchmarks.run_experiment --preset smoke --policies none,fixed,adaptive,slo_aware,goodput_aware

bench-full:
	$(PYTHON) -m benchmarks.run_experiment --preset full --resume

docker-build:
	docker build -t dbserve:latest .

docker-up:
	docker compose up --build
