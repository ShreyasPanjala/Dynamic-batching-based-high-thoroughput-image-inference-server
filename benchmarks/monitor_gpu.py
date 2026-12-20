from __future__ import annotations

import argparse
import csv
import subprocess
import time
from pathlib import Path


def _query_pynvml(handle: object) -> list[str]:
    import pynvml

    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    try:
        power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
        power_w = f"{power_mw / 1000.0:.2f}"
    except Exception:
        power_w = "0.0"
    try:
        sm_clock = str(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
    except Exception:
        sm_clock = "0"
    mem_used_mb = f"{mem.used / (1024.0 * 1024.0):.1f}"
    return [
        str(util.gpu),
        str(util.memory),
        mem_used_mb,
        str(temp),
        power_w,
        sm_clock,
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Background NVIDIA GPU Telemetry Logger")
    parser.add_argument("--out", required=True, help="Output CSV path for GPU telemetry metrics")
    parser.add_argument(
        "--interval", type=float, default=0.5, help="Sampling interval in seconds (default: 0.5)"
    )
    args = parser.parse_args()

    fields = [
        "timestamp",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "temperature.gpu",
        "power.draw",
        "clocks.sm",
    ]
    out_path = Path(args.out)
    if not out_path.is_absolute():
        root_dir = Path(__file__).resolve().parent.parent
        out_path = root_dir / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    nvml_handle = None
    try:
        import pynvml

        pynvml.nvmlInit()
        nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        nvml_handle = None

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        backend = "pynvml" if nvml_handle is not None else "nvidia-smi"
        print(
            f"Logging GPU metrics ({backend}) to {out_path} every {args.interval}s. "
            "Press Ctrl+C to stop."
        )
        try:
            while True:
                try:
                    if nvml_handle is not None:
                        metrics = _query_pynvml(nvml_handle)
                    else:
                        result = subprocess.run(
                            [
                                "nvidia-smi",
                                "--query-gpu=" + ",".join(fields[1:]),
                                "--format=csv,noheader,nounits",
                            ],
                            capture_output=True,
                            text=True,
                        )
                        if result.returncode != 0:
                            raise RuntimeError(f"nvidia-smi failed: {result.stderr.strip()}")
                        metrics = [
                            x.strip() for x in result.stdout.strip().splitlines()[0].split(",")
                        ]
                    writer.writerow([round(time.time(), 3), *metrics])
                    f.flush()
                except Exception:
                    # Tolerate transient NVML driver errors instead of dropping the whole log.
                    pass
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped GPU monitoring.")


if __name__ == "__main__":
    main()
