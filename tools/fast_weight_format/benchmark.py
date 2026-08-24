#!/usr/bin/env python3
"""Measure FTW1 one-block reads against GGUF per-tensor reads."""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

try:
    from .convert import ALIGNMENT, HEADER_BYTES, INDEX_ENTRY_BYTES, build_groups, parse_gguf
except ImportError:
    from convert import ALIGNMENT, HEADER_BYTES, INDEX_ENTRY_BYTES, build_groups, parse_gguf


def parse_experts(value: str) -> list[tuple[int, int]]:
    result = []
    for item in value.split(","):
        layer, expert = item.split(":", 1)
        result.append((int(layer), int(expert)))
    return result


def read_range(stream, offset: int, length: int) -> int:
    stream.seek(offset)
    remaining = length
    checksum = 0
    while remaining:
        chunk = stream.read(min(1024 * 1024, remaining))
        if not chunk:
            raise RuntimeError("short read during benchmark")
        checksum = (checksum + sum(chunk)) & 0xFFFFFFFF
        remaining -= len(chunk)
    return checksum


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * fraction))
    return ordered[index]


def benchmark_ftw1(path: Path, experts: list[tuple[int, int]], iterations: int) -> dict[str, object]:
    with path.open("rb") as raw_header:
        header = raw_header.read(88)
    index_offset = struct.unpack_from("<Q", header, 56)[0]
    experts_per_layer = struct.unpack_from("<I", header, 36)[0]
    samples = []
    total_bytes = 0
    total_ops = 0
    with path.open("rb") as stream:
        entries = []
        for layer, expert in experts:
            entry_offset = index_offset + (layer * experts_per_layer + expert) * INDEX_ENTRY_BYTES
            stream.seek(entry_offset)
            entry = stream.read(INDEX_ENTRY_BYTES)
            block_offset, block_bytes = struct.unpack_from("<QQ", entry)
            entries.append((block_offset, block_bytes))
        for _ in range(iterations):
            start = time.perf_counter_ns()
            checksum = 0
            for block_offset, block_bytes in entries:
                checksum ^= read_range(stream, block_offset, block_bytes)
                total_bytes += block_bytes
                total_ops += 1
            samples.append((time.perf_counter_ns() - start) / 1_000_000.0)
    return {
        "median_ms": percentile(samples, 0.5),
        "p95_ms": percentile(samples, 0.95),
        "bytes_per_iteration": total_bytes // iterations,
        "read_ops_per_iteration": total_ops // iterations,
        "checksum": checksum,
    }


def benchmark_gguf(path: Path, experts: list[tuple[int, int]], iterations: int,
                   layer_count: int | None, experts_per_layer: int | None) -> dict[str, object]:
    metadata, infos, data_start = parse_gguf(path)
    if experts_per_layer is None:
        experts_per_layer = max(expert for _, expert in experts) + 1
    groups = build_groups(path, infos, data_start, experts_per_layer, -1)
    samples = []
    total_bytes = 0
    total_ops = 0
    with path.open("rb") as stream:
        selected = [groups[key] for key in experts]
        for _ in range(iterations):
            start = time.perf_counter_ns()
            checksum = 0
            for group in selected:
                for tensor in group.tensors:
                    checksum ^= read_range(stream, tensor.source_offset, tensor.byte_length)
                    total_bytes += tensor.byte_length
                    total_ops += 1
            samples.append((time.perf_counter_ns() - start) / 1_000_000.0)
    return {
        "median_ms": percentile(samples, 0.5),
        "p95_ms": percentile(samples, 0.95),
        "bytes_per_iteration": total_bytes // iterations,
        "read_ops_per_iteration": total_ops // iterations,
        "checksum": checksum,
        "metadata_alignment": metadata.get("general.alignment", 32),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--ftw1", type=Path, required=True)
    parser.add_argument("--experts", default="0:0", help="comma-separated layer:expert pairs")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--layer-count", type=int)
    parser.add_argument("--experts-per-layer", type=int)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    experts = parse_experts(args.experts)
    if args.iterations <= 0:
        raise SystemExit("--iterations must be positive")
    report = {
        "gguf": benchmark_gguf(args.gguf, experts, args.iterations, args.layer_count, args.experts_per_layer),
        "ftw1": benchmark_ftw1(args.ftw1, experts, args.iterations),
        "experts": [f"{layer}:{expert}" for layer, expert in experts],
        "alignment_bytes": ALIGNMENT,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
