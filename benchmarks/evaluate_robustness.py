from __future__ import annotations

import argparse
import json
import mimetypes
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from dbserve.app import create_app
from dbserve.config import load_settings


def evaluate_robustness(
    manifest_path: Path,
    device: str = "cpu",
    max_content_length_mb: int = 10,
) -> dict[str, Any]:
    """Run the custom robustness corpus through FastAPI /predict and verify expected outcomes."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(manifest["root"])
    items = manifest["items"]

    cfg = load_settings(
        mode="fixed",
        device=device,
        preprocess_workers=0,
        max_content_length_mb=max_content_length_mb,
        warmup_batches=False,
    )
    app = create_app(cfg)
    results: list[dict[str, Any]] = []
    passed = 0

    with TestClient(app) as client:
        for entry in items:
            fpath = root / entry["path"]
            data = fpath.read_bytes()
            mime, _ = mimetypes.guess_type(fpath.name)
            resp = client.post(
                "/predict",
                files={"file": (fpath.name, data, mime or "application/octet-stream")},
            )
            expected = entry["expected_outcome"]
            ok = (
                (expected == "accept" and resp.status_code == 200)
                or (expected == "reject_400" and resp.status_code == 400)
                or (expected == "reject_413" and resp.status_code == 413)
            )
            if ok:
                passed += 1
            results.append(
                {
                    "path": entry["path"],
                    "partition": entry["partition"],
                    "transform": entry["transform"],
                    "expected": expected,
                    "status_code": resp.status_code,
                    "passed": ok,
                }
            )

    return {
        "dataset": manifest["dataset"],
        "seed": manifest.get("seed"),
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate dbserve against custom robustness corpus"
    )
    parser.add_argument("--manifest", default="data/manifests/robustness.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    report = evaluate_robustness(Path(args.manifest), device=args.device)
    text = json.dumps(report, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
