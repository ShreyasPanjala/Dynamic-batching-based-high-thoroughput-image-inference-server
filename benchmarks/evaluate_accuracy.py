from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dbserve.models.runner import ImageModel
from dbserve.preprocess import Preprocessor


def evaluate_imagenetv2(
    manifest_path: Path,
    model_name: str = "resnet18",
    device: str | None = None,
    batch_size: int = 32,
    max_samples: int | None = None,
    seed: int = 42,
    check_fp16: bool = True,
    check_seq_vs_batch: bool = True,
) -> dict[str, Any]:
    """Evaluate ImageNet-V2 Top-1/Top-5 accuracy, FP32 vs FP16 agreement, and batch parity.

    Uses numeric class IDs from the manifest directly against torchvision ImageNet indices.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != "imagenetv2-matched-frequency":
        raise ValueError(
            f"Expected imagenetv2-matched-frequency manifest, got {manifest.get('dataset')!r}"
        )

    root = Path(manifest["root"])
    items = list(manifest["items"])
    if max_samples is not None and max_samples > 0 and len(items) > max_samples:
        rng = np.random.default_rng(seed)
        idxs = sorted(int(i) for i in rng.choice(len(items), size=max_samples, replace=False))
        items = [items[i] for i in idxs]

    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model_fp32 = ImageModel(
        model_name=model_name,
        device=dev,
        precision="fp32",
        max_batch_size=batch_size,
        top_k=5,
        warmup=True,
    )
    prep = Preprocessor(
        workers=0,
        resize_size=model_fp32.spec.resize_size,
        crop_size=model_fp32.spec.crop_size,
    )

    tensors: list[torch.Tensor] = []
    labels: list[int] = []
    for entry in items:
        data = (root / entry["path"]).read_bytes()
        tensors.append(prep.preprocess_sync(data))
        labels.append(int(entry["class_id"]))
    prep.close()

    fp32_preds: list[dict[str, Any]] = []
    for i in range(0, len(tensors), batch_size):
        preds, _ = model_fp32.infer_timed(tensors[i : i + batch_size])
        fp32_preds.extend(preds)

    top1_ok = sum(1 for p, y in zip(fp32_preds, labels, strict=True) if int(p["class_id"]) == y)
    top5_ok = sum(
        1
        for p, y in zip(fp32_preds, labels, strict=True)
        if y in [int(k["class_id"]) for k in p["top_k"]]
    )
    n = len(labels)
    report: dict[str, Any] = {
        "dataset": manifest["dataset"],
        "model_name": model_name,
        "device": str(model_fp32.device),
        "batch_size": batch_size,
        "samples": n,
        "seed": seed,
        "fp32_top1": round(top1_ok / n, 4) if n else None,
        "fp32_top5": round(top5_ok / n, 4) if n else None,
    }

    if check_seq_vs_batch:
        sample_n = min(32, n)
        seq_match = 0
        for i in range(sample_n):
            p_seq, _ = model_fp32.infer_timed([tensors[i]])
            if int(p_seq[0]["class_id"]) == int(fp32_preds[i]["class_id"]):
                seq_match += 1
        report["seq_vs_batch_samples"] = sample_n
        report["seq_vs_batch_top1_agreement"] = round(seq_match / sample_n, 4) if sample_n else None

    if check_fp16 and model_fp32.device.type == "cuda":
        model_fp16 = ImageModel(
            model_name=model_name,
            device=dev,
            precision="fp16",
            max_batch_size=batch_size,
            top_k=5,
            warmup=True,
        )
        fp16_preds: list[dict[str, Any]] = []
        for i in range(0, len(tensors), batch_size):
            preds, _ = model_fp16.infer_timed(tensors[i : i + batch_size])
            fp16_preds.extend(preds)
        agree = sum(
            1
            for a, b in zip(fp32_preds, fp16_preds, strict=True)
            if int(a["class_id"]) == int(b["class_id"])
        )
        fp16_t1 = sum(1 for p, y in zip(fp16_preds, labels, strict=True) if int(p["class_id"]) == y)
        report["fp16_top1"] = round(fp16_t1 / n, 4) if n else None
        report["fp32_vs_fp16_top1_agreement"] = round(agree / n, 4) if n else None
    else:
        report["fp32_vs_fp16_top1_agreement"] = None
        report["fp16_skipped_reason"] = (
            "CUDA not available" if model_fp32.device.type != "cuda" else "disabled"
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate dbserve on ImageNet-V2")
    parser.add_argument("--manifest", default="data/manifests/imagenetv2.json")
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    report = evaluate_imagenetv2(
        manifest_path=Path(args.manifest),
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    text = json.dumps(report, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
