from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dbserve.models.registry import MODEL_SPECS, load_torchvision_model


def export_model_onnx(
    model_name: str,
    out_root: Path,
    opset: int = 17,
) -> Path:
    """Export a registered torchvision model to ONNX with dynamic batch dimension."""
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unsupported model: {model_name}")

    net, _, spec, _ = load_torchvision_model(model_name)
    net = net.eval().cpu()

    model_dir = out_root / model_name / "1"
    model_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = model_dir / "model.onnx"

    dummy = torch.randn(1, 3, spec.crop_size, spec.crop_size, dtype=torch.float32)
    torch.onnx.export(
        net,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        dynamo=False,
    )
    print(f"Exported {model_name} ONNX -> {onnx_path}")
    return onnx_path


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Export vision models to ONNX for Triton / ORT")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["resnet50"],
        help="Models to export (resnet18, resnet50, vit_b_16)",
    )
    parser.add_argument(
        "--repo",
        default=str(root / "model_repository"),
        help="Triton model_repository output directory",
    )
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    out_root = Path(args.repo)
    for m in args.models:
        export_model_onnx(m, out_root, opset=args.opset)


if __name__ == "__main__":
    main()
