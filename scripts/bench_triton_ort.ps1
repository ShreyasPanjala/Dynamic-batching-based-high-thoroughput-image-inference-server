$ErrorActionPreference = "Stop"
.\.venv\Scripts\python benchmarks/triton/export_onnx.py --models resnet50
.\.venv\Scripts\python benchmarks/triton/triton_client_bench.py --backend ort --model resnet50 --rate 60 --duration 5 --seed 43 --out results/ort_poisson_60
.\.venv\Scripts\python benchmarks/triton/triton_client_bench.py --backend ort --model resnet50 --rate 140 --duration 5 --seed 43 --out results/ort_poisson_140
