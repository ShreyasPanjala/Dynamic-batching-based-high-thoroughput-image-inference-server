from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch.nn as nn
from torchvision.models import (
    ResNet18_Weights,
    ResNet50_Weights,
    ViT_B_16_Weights,
    resnet18,
    resnet50,
    vit_b_16,
)

_CLASSES_PATH = Path(__file__).with_name("imagenet_classes.json")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    resize_size: int
    crop_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    safe_max_batch_8gb: int
    supports_channels_last: bool


MODEL_SPECS: dict[str, ModelSpec] = {
    "resnet18": ModelSpec(
        name="resnet18",
        resize_size=256,
        crop_size=224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        safe_max_batch_8gb=64,
        supports_channels_last=True,
    ),
    "resnet50": ModelSpec(
        name="resnet50",
        resize_size=232,
        crop_size=224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        safe_max_batch_8gb=32,
        supports_channels_last=True,
    ),
    "vit_b_16": ModelSpec(
        name="vit_b_16",
        resize_size=256,
        crop_size=224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        safe_max_batch_8gb=32,
        supports_channels_last=False,
    ),
}


def load_imagenet_classes() -> list[str]:
    """Load the bundled 1,000 ImageNet class names."""
    data: list[str] = json.loads(_CLASSES_PATH.read_text(encoding="utf-8"))
    return data


def load_torchvision_model(name: str) -> tuple[nn.Module, Any, ModelSpec, list[str]]:
    """Load a supported torchvision vision model, its transforms, spec, and labels."""
    if name not in MODEL_SPECS:
        supported = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Unknown model '{name}'. Supported models: {supported}")

    spec = MODEL_SPECS[name]
    if name == "resnet18":
        weights_18 = ResNet18_Weights.DEFAULT
        net: nn.Module = resnet18(weights=weights_18)
        transforms = weights_18.transforms()
        cats = list(weights_18.meta["categories"])
    elif name == "resnet50":
        weights_50 = ResNet50_Weights.DEFAULT
        net = resnet50(weights=weights_50)
        transforms = weights_50.transforms()
        cats = list(weights_50.meta["categories"])
    else:
        weights_vit = ViT_B_16_Weights.DEFAULT
        net = vit_b_16(weights=weights_vit)
        transforms = weights_vit.transforms()
        cats = list(weights_vit.meta["categories"])

    categories = load_imagenet_classes() if _CLASSES_PATH.exists() else cats
    return net, transforms, spec, categories
