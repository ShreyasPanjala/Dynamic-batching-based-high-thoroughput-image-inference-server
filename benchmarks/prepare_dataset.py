from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

IMAGENETV2_URL = (
    "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/"
    "imagenetv2-matched-frequency.tar.gz"
)
COCO_VAL2017_URL = "http://images.cocodataset.org/zips/val2017.zip"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_free_disk_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def download_file(url: str, dest: Path, min_free_gb: float = 2.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using cached download: {dest} ({dest.stat().st_size:,} bytes)")
        return dest
    free_gb = check_free_disk_gb(dest.parent)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Insufficient disk space ({free_gb:.2f} GiB free, need >= {min_free_gb:.2f} GiB)."
        )
    print(f"Downloading {url} -> {dest} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "dbserve-dataset-prepare/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)
    print(f"Downloaded {dest} ({dest.stat().st_size:,} bytes)")
    return dest


def build_imagenetv2_manifest(dataset_root: Path, manifest_path: Path) -> dict[str, Any]:
    """Build manifest mapping ImageNet-V2 numeric directory names directly to int class IDs."""
    # Find the folder containing numeric class directories "0".."999"
    class_dirs = [
        d
        for d in dataset_root.rglob("*")
        if d.is_dir() and d.name.isdigit() and 0 <= int(d.name) < 1000
    ]
    if not class_dirs:
        raise FileNotFoundError(f"No numeric ImageNet-V2 class directories found in {dataset_root}")

    # Sort strictly by integer value, never lexicographically
    class_dirs.sort(key=lambda d: int(d.name))
    base_dir = class_dirs[0].parent
    items: list[dict[str, Any]] = []
    seen_classes: set[int] = set()
    for cdir in class_dirs:
        cid = int(cdir.name)
        seen_classes.add(cid)
        for img_path in sorted(
            p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ):
            rel = str(img_path.relative_to(base_dir)).replace("\\", "/")
            items.append(
                {
                    "path": rel,
                    "class_id": cid,
                    "file_size_bytes": img_path.stat().st_size,
                }
            )

    manifest: dict[str, Any] = {
        "dataset": "imagenetv2-matched-frequency",
        "source_url": IMAGENETV2_URL,
        "root": str(base_dir).replace("\\", "/"),
        "class_mapping": "numeric_dir_name_as_int_matching_torchvision_imagenet_1k",
        "num_classes": len(seen_classes),
        "num_images": len(items),
        "items": items,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_coco_manifest(
    val_dir: Path,
    manifest_path: Path,
    archive_sha256: str | None = None,
) -> dict[str, Any]:
    imgs = sorted(p for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not imgs:
        raise FileNotFoundError(f"No images found in {val_dir}")
    items: list[dict[str, Any]] = []
    for p in imgs:
        w: int | None = None
        h: int | None = None
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception:
            w, h = None, None
        items.append(
            {
                "path": p.name,
                "width": w,
                "height": h,
                "file_size_bytes": p.stat().st_size,
            }
        )
    manifest: dict[str, Any] = {
        "dataset": "coco-val2017",
        "source_url": COCO_VAL2017_URL,
        "archive_sha256": archive_sha256,
        "root": str(val_dir).replace("\\", "/"),
        "class_mapping": "none_serving_workload_only",
        "num_images": len(items),
        "items": items,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def generate_robustness_corpus(
    out_dir: Path,
    manifest_path: Path,
    seed: int = 2026,
) -> dict[str, Any]:
    """Deterministically generate valid, corrupted, and rejected image partitions."""
    valid_dir = out_dir / "valid"
    corrupted_dir = out_dir / "corrupted"
    rejected_dir = out_dir / "rejected"
    for d in (valid_dir, corrupted_dir, rejected_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    def _base_rgb(w: int, h: int) -> Image.Image:
        arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        return Image.fromarray(arr, mode="RGB")

    entries: list[dict[str, Any]] = []

    def _save_entry(
        partition: str, path: Path, transform: str, params: dict[str, Any], expected: str
    ) -> None:
        rel = str(path.relative_to(out_dir)).replace("\\", "/")
        entries.append(
            {
                "path": rel,
                "partition": partition,
                "transform": transform,
                "params": params,
                "expected_outcome": expected,
                "file_size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    # --- Valid partition ---
    gray_arr = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
    p = valid_dir / "grayscale.jpg"
    Image.fromarray(gray_arr, mode="L").save(p, format="JPEG", quality=92)
    _save_entry("valid", p, "grayscale_L", {"size": [256, 256]}, "accept")

    rgba_arr = rng.integers(0, 256, size=(256, 256, 4), dtype=np.uint8)
    rgba_arr[..., 3] = 128
    p = valid_dir / "transparent_rgba.png"
    Image.fromarray(rgba_arr, mode="RGBA").save(p, format="PNG")
    _save_entry("valid", p, "transparent_RGBA", {"size": [256, 256], "alpha": 128}, "accept")

    p = valid_dir / "wide_aspect.jpg"
    _base_rgb(640, 128).save(p, format="JPEG", quality=90)
    _save_entry("valid", p, "aspect_ratio_wide", {"size": [640, 128]}, "accept")

    p = valid_dir / "tall_aspect.jpg"
    _base_rgb(128, 640).save(p, format="JPEG", quality=90)
    _save_entry("valid", p, "aspect_ratio_tall", {"size": [128, 640]}, "accept")

    p = valid_dir / "small_16x16.png"
    _base_rgb(16, 16).save(p, format="PNG")
    _save_entry("valid", p, "small_image", {"size": [16, 16]}, "accept")

    p = valid_dir / "highres_2048x1536.jpg"
    _base_rgb(2048, 1536).save(p, format="JPEG", quality=85)
    _save_entry("valid", p, "high_resolution", {"size": [2048, 1536]}, "accept")

    base = _base_rgb(320, 320)
    p = valid_dir / "blur_r3.jpg"
    base.filter(ImageFilter.GaussianBlur(radius=3.0)).save(p, format="JPEG", quality=90)
    _save_entry("valid", p, "gaussian_blur", {"radius": 3.0}, "accept")

    noise_arr = np.clip(
        np.asarray(base, dtype=np.float32) + rng.normal(0.0, 25.0, size=(320, 320, 3)),
        0,
        255,
    ).astype(np.uint8)
    p = valid_dir / "gaussian_noise_s25.jpg"
    Image.fromarray(noise_arr, mode="RGB").save(p, format="JPEG", quality=90)
    _save_entry("valid", p, "gaussian_noise", {"sigma": 25.0}, "accept")

    p = valid_dir / "brightness_dark.jpg"
    ImageEnhance.Brightness(base).enhance(0.4).save(p, format="JPEG", quality=90)
    _save_entry("valid", p, "brightness", {"factor": 0.4}, "accept")

    p = valid_dir / "brightness_bright.jpg"
    ImageEnhance.Brightness(base).enhance(1.8).save(p, format="JPEG", quality=90)
    _save_entry("valid", p, "brightness", {"factor": 1.8}, "accept")

    # --- Corrupted partition ---
    buf = io.BytesIO()
    base.save(buf, format="JPEG", quality=90)
    full_jpeg = buf.getvalue()
    p = corrupted_dir / "truncated.jpg"
    p.write_bytes(full_jpeg[: len(full_jpeg) // 4])
    _save_entry("corrupted", p, "truncated_jpeg", {"keep_fraction": 0.25}, "reject_400")

    p = corrupted_dir / "random_bytes.jpg"
    p.write_bytes(rng.bytes(512))
    _save_entry("corrupted", p, "random_bytes", {"bytes": 512}, "reject_400")

    p = corrupted_dir / "empty.jpg"
    p.write_bytes(b"")
    _save_entry("corrupted", p, "empty_file", {"bytes": 0}, "reject_400")

    p = corrupted_dir / "bad_header.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\nCORRUPT")
    _save_entry("corrupted", p, "malformed_png_header", {}, "reject_400")

    # --- Rejected partition (oversized payload > 10 MiB default limit) ---
    p = rejected_dir / "oversized_payload.jpg"
    p.write_bytes(b"\xff\xd8\xff" + b"\x00" * (10 * 1024 * 1024 + 1024))
    _save_entry("rejected", p, "oversized_payload_bytes", {"bytes": p.stat().st_size}, "reject_413")

    manifest: dict[str, Any] = {
        "dataset": "custom-robustness-corpus",
        "seed": seed,
        "root": str(out_dir).replace("\\", "/"),
        "partitions": {
            "valid": sum(1 for e in entries if e["partition"] == "valid"),
            "corrupted": sum(1 for e in entries if e["partition"] == "corrupted"),
            "rejected": sum(1 for e in entries if e["partition"] == "rejected"),
        },
        "num_images": len(entries),
        "items": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def prepare_imagenetv2(data_dir: Path) -> dict[str, Any]:
    raw_archive = data_dir / "raw" / "imagenetv2-matched-frequency.tar.gz"
    extract_dir = data_dir / "imagenetv2"
    download_file(IMAGENETV2_URL, raw_archive, min_free_gb=4.0)
    archive_sha = sha256_file(raw_archive)
    if not (extract_dir / "imagenetv2-matched-frequency-format-val").exists() and not any(
        extract_dir.glob("*/0")
    ):
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {raw_archive} -> {extract_dir} ...")
        with tarfile.open(raw_archive, "r:*") as tf:
            tf.extractall(extract_dir)
    manifest = build_imagenetv2_manifest(extract_dir, data_dir / "manifests" / "imagenetv2.json")
    manifest["archive_sha256"] = archive_sha
    (data_dir / "manifests" / "imagenetv2.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def prepare_coco(data_dir: Path) -> dict[str, Any]:
    raw_archive = data_dir / "raw" / "val2017.zip"
    extract_dir = data_dir / "coco"
    download_file(COCO_VAL2017_URL, raw_archive, min_free_gb=4.0)
    archive_sha = sha256_file(raw_archive)
    val_dir = extract_dir / "val2017"
    if not val_dir.exists() or not any(val_dir.glob("*.jpg")):
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {raw_archive} -> {extract_dir} ...")
        with zipfile.ZipFile(raw_archive, "r") as zf:
            zf.extractall(extract_dir)
    return build_coco_manifest(val_dir, data_dir / "manifests" / "coco_val2017.json", archive_sha)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare datasets and manifests for dbserve")
    parser.add_argument(
        "--dataset",
        choices=["robustness", "imagenetv2", "coco", "all"],
        default="robustness",
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data_dir = Path(args.data_dir) if Path(args.data_dir).is_absolute() else root / args.data_dir

    if args.dataset in ("robustness", "all"):
        m = generate_robustness_corpus(
            data_dir / "robustness", data_dir / "manifests" / "robustness.json", seed=args.seed
        )
        print(f"Robustness corpus ready: {m['partitions']}")
    if args.dataset in ("imagenetv2", "all"):
        m = prepare_imagenetv2(data_dir)
        print(f"ImageNet-V2 ready: {m['num_images']} images, {m['num_classes']} classes")
    if args.dataset in ("coco", "all"):
        m = prepare_coco(data_dir)
        print(f"COCO val2017 ready: {m['num_images']} images")


if __name__ == "__main__":
    main()
