#!/usr/bin/env python3
"""Compare measured CPU expert GEMV with a PCIe-transfer plus launch model."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def find_benchmark(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    candidates = [
        ROOT / "build" / "Release" / "benchmark_cpu_kernels.exe",
        ROOT / "build" / "Debug" / "benchmark_cpu_kernels.exe",
        ROOT / "build" / "benchmark_cpu_kernels",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("benchmark_cpu_kernels is not built; run the CMake build first")


def run_cpu_benchmark(args: argparse.Namespace) -> dict[str, object]:
    command = [
        str(find_benchmark(args.binary)),
        "--type",
        args.type,
        "--isa",
        args.isa,
        "--rows",
        str(args.rows),
        "--cols",
        str(args.cols),
        "--threads",
        str(args.threads),
        "--iterations",
        str(args.iterations),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "CPU benchmark failed")
    return json.loads(result.stdout)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--type", default="Q8_0", choices=["IQ2_XXS", "Q2_K", "IQ3_XXS", "Q4_K_M", "Q8_0"])
    parser.add_argument("--isa", default="auto", choices=["auto", "scalar", "avx2", "avx512"])
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--pcie-gbps", type=float, default=24.0, help="effective host-to-device bandwidth")
    parser.add_argument("--gpu-launch-us", type=float, default=10.0)
    parser.add_argument("--binary", help="benchmark_cpu_kernels executable")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        cpu = run_cpu_benchmark(args)
    except (FileNotFoundError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    weight_bytes = float(cpu["weight_bytes"])
    transfer_us = weight_bytes / (args.pcie_gbps * 1_000_000_000.0) * 1_000_000.0
    gpu_path_us = transfer_us + args.gpu_launch_us
    report = {
        "measurement": cpu,
        "assumptions": {
            "pcie_gbps": args.pcie_gbps,
            "gpu_launch_us": args.gpu_launch_us,
            "gpu_path": "PCIe transfer + GPU launch",
        },
        "comparison": {
            "cpu_gemv_us": cpu["gemv_us"],
            "pcie_transfer_us": transfer_us,
            "gpu_path_us": gpu_path_us,
            "cpu_wins": float(cpu["gemv_us"]) < gpu_path_us,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
