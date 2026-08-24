#!/usr/bin/env python3
"""Create a small real-GGUF/FTW1 fixture and aligned request manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

try:
    from .convert import (
        ConversionError,
        ExpertGroup,
        build_groups,
        infer_geometry,
        parse_gguf,
        write_ftw1,
    )
except ImportError:
    from convert import (  # type: ignore[no-redef]
        ConversionError,
        ExpertGroup,
        build_groups,
        infer_geometry,
        parse_gguf,
        write_ftw1,
    )


ALIGNMENT = 4096
INDEX_ENTRY_BYTES = 64
DEFAULT_EXPERTS = ",".join(f"{layer}:{expert}" for layer in range(4) for expert in range(8))


def align_up(value: int) -> int:
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def aligned_request(offset: int, length: int) -> tuple[int, int]:
    if offset < 0 or length <= 0:
        raise ValueError("offset must be non-negative and length must be positive")
    start = offset - offset % ALIGNMENT
    return start, align_up(offset + length) - start


def parse_experts(value: str) -> list[tuple[int, int]]:
    result = []
    for item in value.split(","):
        layer, expert = item.split(":", 1)
        result.append((int(layer), int(expert)))
    return result


def hash_range(stream, offset: int, length: int) -> str:
    stream.seek(offset)
    digest = hashlib.sha256()
    remaining = length
    while remaining:
        chunk = stream.read(min(1024 * 1024, remaining))
        if not chunk:
            raise ConversionError("short read while hashing source tensor")
        digest.update(chunk)
        remaining -= len(chunk)
    return digest.hexdigest()


def read_ftw1_entry(stream, index_offset: int, experts_per_layer: int,
                    layer: int, expert: int) -> tuple[int, int]:
    entry_offset = index_offset + (layer * experts_per_layer + expert) * INDEX_ENTRY_BYTES
    stream.seek(entry_offset)
    raw = stream.read(INDEX_ENTRY_BYTES)
    if len(raw) != INDEX_ENTRY_BYTES:
        raise ConversionError("short read from FTW1 index")
    block_offset, block_bytes = struct.unpack_from("<QQ", raw)
    if not block_offset or not block_bytes:
        raise ConversionError(f"FTW1 expert {layer}:{expert} is empty")
    if block_offset % ALIGNMENT or block_bytes % ALIGNMENT:
        raise ConversionError("FTW1 index contains an unaligned block")
    return block_offset, block_bytes


def ftw1_tensor_hashes(stream, block_offset: int, block_bytes: int) -> dict[str, str]:
    stream.seek(block_offset)
    block = stream.read(block_bytes)
    if len(block) != block_bytes:
        raise ConversionError("short read from FTW1 expert block")
    tensor_count = struct.unpack_from("<I", block, 16)[0]
    hashes = {}
    for index in range(tensor_count):
        descriptor = 64 + index * 64
        data_offset, byte_length = struct.unpack_from("<QQ", block, descriptor + 8)
        name_offset, name_length = struct.unpack_from("<II", block, descriptor + 24)
        name = block[name_offset : name_offset + name_length].decode("utf-8")
        end = data_offset + byte_length
        if end > len(block):
            raise ConversionError("FTW1 tensor descriptor exceeds its block")
        hashes[name] = hashlib.sha256(block[data_offset:end]).hexdigest()
    return hashes


def write_manifest(path: Path, rows: list[tuple[int, int, int, int, int, int]]) -> None:
    with path.open("w", encoding="ascii", newline="") as stream:
        stream.write("# layer expert logical_offset logical_length read_offset read_length\n")
        for row in rows:
            stream.write("\t".join(str(value) for value in row) + "\n")


def prepare(source: Path, ftw1: Path, manifest_dir: Path,
            experts_text: str) -> dict[str, object]:
    metadata, infos, data_start = parse_gguf(source)
    layer_count, experts_per_layer = infer_geometry(metadata, infos, None, None)
    groups = build_groups(source, infos, data_start, experts_per_layer, -1)
    requested = list(dict.fromkeys(parse_experts(experts_text)))
    if not requested:
        raise ConversionError("at least one expert is required")
    selected: dict[tuple[int, int], ExpertGroup] = {}
    for key in requested:
        if key not in groups:
            raise ConversionError(f"expert {key[0]}:{key[1]} is not present in GGUF")
        selected[key] = groups[key]

    ftw1.parent.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    file_bytes, group_count = write_ftw1(
        source, ftw1, layer_count, experts_per_layer, selected, {}
    )

    standard_rows = []
    for group in selected.values():
        for tensor in group.tensors:
            read_offset, read_length = aligned_request(tensor.source_offset, tensor.byte_length)
            standard_rows.append((
                group.layer, group.expert, tensor.source_offset, tensor.byte_length,
                read_offset, read_length,
            ))

    with ftw1.open("rb") as stream:
        header = stream.read(88)
        index_offset = struct.unpack_from("<Q", header, 56)[0]
        stored_experts = struct.unpack_from("<I", header, 36)[0]
        ftw1_rows = []
        for layer, expert in requested:
            block_offset, block_bytes = read_ftw1_entry(
                stream, index_offset, stored_experts, layer, expert
            )
            ftw1_rows.append((layer, expert, block_offset, block_bytes, block_offset, block_bytes))

    fidelity = []
    with source.open("rb") as source_stream, ftw1.open("rb") as ftw1_stream:
        for group in selected.values():
            block_offset, block_bytes = next(
                (row[2], row[3]) for row in ftw1_rows
                if row[0] == group.layer and row[1] == group.expert
            )
            actual_hashes = ftw1_tensor_hashes(ftw1_stream, block_offset, block_bytes)
            for tensor in group.tensors:
                source_hash = hash_range(source_stream, tensor.source_offset, tensor.byte_length)
                actual_hash = actual_hashes.get(tensor.name)
                fidelity.append({
                    "layer": group.layer,
                    "expert": group.expert,
                    "tensor": tensor.name,
                    "source_sha256": source_hash,
                    "ftw1_sha256": actual_hash,
                    "match": source_hash == actual_hash,
                })

    write_manifest(manifest_dir / "gguf.tsv", standard_rows)
    write_manifest(manifest_dir / "ftw1.tsv", ftw1_rows)
    report = {
        "source": str(source.resolve()),
        "source_bytes": source.stat().st_size,
        "ftw1": str(ftw1.resolve()),
        "ftw1_bytes": file_bytes,
        "geometry": {"layers": layer_count, "experts_per_layer": experts_per_layer},
        "experts": [f"{layer}:{expert}" for layer, expert in requested],
        "standard_request_count": len(standard_rows),
        "ftw1_request_count": len(ftw1_rows),
        "alignment_bytes": ALIGNMENT,
        "fidelity": fidelity,
        "byte_for_byte_fidelity": all(item["match"] for item in fidelity),
        "populated_blocks": group_count,
    }
    (manifest_dir / "metadata.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("ftw1", type=Path)
    parser.add_argument("manifest_dir", type=Path)
    parser.add_argument("--experts", default=DEFAULT_EXPERTS)
    args = parser.parse_args()
    try:
        report = prepare(args.source, args.ftw1, args.manifest_dir, args.experts)
    except (ConversionError, OSError, ValueError, struct.error) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps({key: report[key] for key in (
        "source_bytes", "ftw1_bytes", "standard_request_count", "ftw1_request_count",
        "alignment_bytes", "byte_for_byte_fidelity",
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
