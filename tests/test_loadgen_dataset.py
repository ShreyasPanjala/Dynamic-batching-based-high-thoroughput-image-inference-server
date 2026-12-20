from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from benchmarks.loadgen import _guess_mime, discover_images
from benchmarks.prepare_dataset import build_imagenetv2_manifest, generate_robustness_corpus
from PIL import Image


def _write_img(path: Path, size: tuple[int, int], fmt: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, format=fmt)


def test_discover_images_deterministic_and_mime(tmp_path: Path) -> None:
    _write_img(tmp_path / "a.jpg", (64, 48), "JPEG", 1)
    _write_img(tmp_path / "b.png", (32, 32), "PNG", 2)
    _write_img(tmp_path / "c.webp", (80, 60), "WEBP", 3)

    all_imgs = discover_images(tmp_path, seed=42)
    assert len(all_imgs) == 3
    by_name = {img.filename: img for img in all_imgs}
    assert by_name["a.jpg"].mime_type == "image/jpeg"
    assert (by_name["a.jpg"].width, by_name["a.jpg"].height) == (64, 48)
    assert by_name["b.png"].mime_type == "image/png"
    assert by_name["c.webp"].mime_type == "image/webp"

    s1 = [i.filename for i in discover_images(tmp_path, max_images=2, seed=99)]
    s2 = [i.filename for i in discover_images(tmp_path, max_images=2, seed=99)]
    assert s1 == s2


def test_imagenetv2_manifest_uses_numeric_sorting(tmp_path: Path) -> None:
    # Ensure class "2" sorts before "10" and preserves exact numeric class_id
    for cid in (10, 2, 0):
        _write_img(tmp_path / str(cid) / "sample.jpg", (32, 32), "JPEG", cid)
    manifest_p = tmp_path / "manifest.json"
    m = build_imagenetv2_manifest(tmp_path, manifest_p)
    ids = [int(item["class_id"]) for item in m["items"]]
    assert ids == [0, 2, 10]
    assert json.loads(manifest_p.read_text(encoding="utf-8"))["num_classes"] == 3


def test_generate_robustness_corpus_partitions(tmp_path: Path) -> None:
    out_dir = tmp_path / "robustness"
    manifest_p = tmp_path / "robustness.json"
    m = generate_robustness_corpus(out_dir, manifest_p, seed=2026)
    assert m["partitions"]["valid"] == 10
    assert m["partitions"]["corrupted"] == 4
    assert m["partitions"]["rejected"] == 1
    assert (out_dir / "valid" / "transparent_rgba.png").exists()
    assert (out_dir / "corrupted" / "empty.jpg").exists()
    assert _guess_mime(out_dir / "valid" / "transparent_rgba.png") == "image/png"
