# Dataset Card — `dbserve` Evaluation Datasets

## Dataset A: ImageNet-V2 Matched Frequency
- **Official Source**: `https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/main` (`imagenetv2-matched-frequency.tar.gz`)
- **Archive Format**: Uncompressed `.tar` archive (`1,264,079,360` bytes) despite `.tar.gz` filename; extracted via `tarfile.open(..., "r:*")`.
- **Archive SHA-256**: `f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c`
- **Manifest**: `data/manifests/imagenetv2.json`
- **Image Count**: `10,000` images across `1,000` classes (10 images/class)
- **Class Mapping**: Numeric directory names (`"0"`–`"999"`) parsed as integers (`int(dir.name)`) and matched directly to `torchvision` ImageNet class indices. **Alphabetical directory ordering is prohibited.**
- **Purpose**:
  - Top-1 and Top-5 ImageNet classification accuracy
  - FP32 vs. FP16 prediction agreement
  - Sequential (`batch_size=1`) vs. batched prediction parity
  - Preprocessing equivalence verification
- **Verified Smoke Evaluation (`resnet18`, `cuda:0`, `n=500`, `seed=42`, `batch_size=32`)**:
  - FP32 Top-1: `0.5900`, FP32 Top-5: `0.8220`
  - FP16 Top-1: `0.5900`, FP32 vs FP16 agreement: `1.0000`
  - Sequential vs batched agreement (`n=32`): `1.0000`
- **Limitations**: Distribution shift relative to ImageNet-1k validation; top-1 accuracy is lower than published ImageNet-1k validation figures.
- **Storage**: Raw images excluded via `.gitignore`; manifest version-controlled under `data/manifests/`.

## Dataset B: COCO 2017 Validation (`val2017`)
- **Official Source**: `http://images.cocodataset.org/zips/val2017.zip` (`777.8 MB`; `https://` returned a hostname-mismatch TLS certificate error for `images.cocodataset.org`, so the official HTTP mirror is used).
- **Archive SHA-256**: `4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05`
- **Manifest**: `data/manifests/coco_val2017.json`
- **Image Count**: `5,000` images (verified after extraction)
- **Class Mapping**: **Not applicable.** Never use COCO object detection annotations for ImageNet classification accuracy.
- **Purpose**:
  - Realistic end-to-end HTTP inference workloads
  - Variable image resolutions, aspect ratios, and JPEG file sizes
  - CPU preprocessing latency & memory profiling
  - Throughput, tail latency, and batching efficiency measurements
- **Storage**: Raw images excluded via `.gitignore`; manifest version-controlled under `data/manifests/`.

## Dataset C: Custom Robustness Corpus
- **Generator**: `python -m benchmarks.prepare_dataset --dataset robustness --data-dir data --seed 2026`
- **Seed**: `2026`
- **Manifest**: `data/manifests/robustness.json` (includes per-file SHA-256, transform name, parameters, and expected outcome)
- **Partitions** (`15` total files):
  - `valid/` (`10`): grayscale (`L`), transparent RGBA PNG, wide aspect (`640x128`), tall aspect (`128x640`), small (`16x16`), high-resolution (`2048x1536`), Gaussian blur (`r=3.0`), Gaussian noise (`sigma=25.0`), brightness dark (`0.4`), brightness bright (`1.8`).
  - `corrupted/` (`4`): truncated JPEG, random bytes (`.jpg`), empty 0-byte file, malformed PNG header.
  - `rejected/` (`1`): oversized payload (`> 10 MiB` default upload limit, expected HTTP 413).
- **Purpose**: Verify deterministic decoding, HTTP 4xx error codes, batch isolation, and memory protection under malformed or adversarial inputs.
- **Verified Evaluation (`cpu`)**: `15/15` passed (`0` failed).
