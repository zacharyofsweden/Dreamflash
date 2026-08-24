#!/usr/bin/env python3
"""Convert GGUF expert tensors into the DREAMFLASH-FTW1 streaming layout."""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable


ALIGNMENT = 4096
HEADER_BYTES = 4096
INDEX_ENTRY_BYTES = 64
BLOCK_HEADER_BYTES = 64
TENSOR_DESC_BYTES = 64
MAGIC = b"DREAMFLASH-FTW1\0"
BLOCK_MAGIC = 0x314B4C42
UINT32_MAX = (1 << 32) - 1
FTW1_FLAG_HOT_CLUSTERED = 1

# GGML type ids are stable wire identifiers in GGUF. These are the formats used
# by the DeepSeek-V4-Flash expert projections.
QUANT_FORMATS = {
    8: (32, 34, "Q8_0"),
    10: (256, 84, "Q2_K"),
    12: (256, 144, "Q4_K"),
    16: (256, 66, "IQ2_XXS"),
    18: (256, 98, "IQ3_XXS"),
}
RAW_FORMATS = {
    0: (1, 4, "F32"),
    1: (1, 2, "F16"),
    30: (1, 2, "BF16"),
}


class ConversionError(RuntimeError):
    """A malformed or unsupported input container."""


class Reader:
    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream

    def read(self, size: int) -> bytes:
        data = self.stream.read(size)
        if len(data) != size:
            raise ConversionError("unexpected end of GGUF file")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        size = self.u64()
        if size > 16 * 1024 * 1024:
            raise ConversionError("GGUF string is unreasonably large")
        try:
            return self.read(size).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ConversionError("GGUF metadata contains invalid UTF-8") from exc

    def tell(self) -> int:
        return self.stream.tell()


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def read_gguf_value(reader: Reader, value_type: int) -> object:
    primitive = {
        0: ("<B", 1),
        1: ("<b", 1),
        2: ("<H", 2),
        3: ("<h", 2),
        4: ("<I", 4),
        5: ("<i", 4),
        6: ("<f", 4),
        7: ("<?", 1),
        10: ("<Q", 8),
        11: ("<q", 8),
        12: ("<d", 8),
    }
    if value_type in primitive:
        format_string, size = primitive[value_type]
        return struct.unpack(format_string, reader.read(size))[0]
    if value_type == 8:
        return reader.string()
    if value_type == 9:
        element_type = reader.u32()
        count = reader.u64()
        if count > 1_000_000:
            raise ConversionError("GGUF metadata array is unreasonably large")
        return [read_gguf_value(reader, element_type) for _ in range(count)]
    raise ConversionError(f"unsupported GGUF metadata type {value_type}")


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dimensions: tuple[int, ...]
    tensor_type: int
    relative_offset: int
    byte_length: int
    block_elements: int
    block_bytes: int
    format_name: str


@dataclass(frozen=True)
class TensorSlice:
    source_offset: int
    byte_length: int
    tensor_type: int
    name: str


@dataclass
class ExpertGroup:
    layer: int
    expert: int
    tensors: list[TensorSlice]
    cluster_rank: int = UINT32_MAX


@dataclass(frozen=True)
class LayoutDescriptor:
    name_hash: int
    data_offset: int
    byte_length: int
    name_offset: int
    name_length: int
    tensor_type: int


@dataclass(frozen=True)
class BlockLayout:
    descriptors: tuple[LayoutDescriptor, ...]
    names: bytes
    payload_end: int
    block_bytes: int


def parse_gguf(path: Path) -> tuple[dict[str, object], list[TensorInfo], int]:
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        reader = Reader(stream)
        if reader.read(4) != b"GGUF":
            raise ConversionError("input is not a GGUF file")
        version = reader.u32()
        if version not in (2, 3):
            raise ConversionError(f"unsupported GGUF version {version}")
        tensor_count = reader.u64()
        metadata_count = reader.u64()
        if tensor_count > 10_000_000 or metadata_count > 1_000_000:
            raise ConversionError("GGUF counts are unreasonably large")

        metadata: dict[str, object] = {}
        for _ in range(metadata_count):
            key = reader.string()
            metadata[key] = read_gguf_value(reader, reader.u32())

        infos: list[TensorInfo] = []
        for _ in range(tensor_count):
            name = reader.string()
            dimensions_count = reader.u32()
            if dimensions_count == 0 or dimensions_count > 8:
                raise ConversionError(f"invalid dimension count for tensor {name!r}")
            dimensions = tuple(reader.u64() for _ in range(dimensions_count))
            tensor_type = reader.u32()
            relative_offset = reader.u64()
            format_info = QUANT_FORMATS.get(tensor_type, RAW_FORMATS.get(tensor_type))
            block_elements, block_bytes, format_name = format_info or (0, 0, f"type_{tensor_type}")
            element_count = 1
            for dimension in dimensions:
                element_count *= dimension
            if block_elements and element_count % block_elements:
                raise ConversionError(f"tensor {name!r} is not block aligned")
            byte_length = element_count // block_elements * block_bytes if block_elements else 0
            infos.append(
                TensorInfo(
                    name,
                    dimensions,
                    tensor_type,
                    relative_offset,
                    byte_length,
                    block_elements,
                    block_bytes,
                    format_name,
                )
            )

        alignment = int(metadata.get("general.alignment", 32))
        if alignment <= 0 or alignment & (alignment - 1):
            raise ConversionError("GGUF general.alignment must be a positive power of two")
        data_start = align_up(reader.tell(), alignment)
        for info in infos:
            end = data_start + info.relative_offset + info.byte_length
            if end > file_size:
                raise ConversionError(f"tensor {info.name!r} extends beyond the GGUF file")
        return metadata, infos, data_start


LAYER_RE = re.compile(r"(?:^|\.)(?:blk|layer)\.(\d+)(?:\.|$)")
EXPERT_RE = re.compile(r"(?:^|[._])(?:expert|experts|exp|exps)[._]?(\d+)(?:[._]|$)")
PROJECTION_RE = re.compile(r"(?:^|[._])(gate|up|down)(?:[._]|$)")


def tensor_candidate(info: TensorInfo) -> tuple[int, int | None, str] | None:
    layer_match = LAYER_RE.search(info.name)
    if not layer_match:
        return None
    projection_match = PROJECTION_RE.search(info.name)
    if not projection_match or "ffn" not in info.name:
        return None
    expert_match = EXPERT_RE.search(info.name)
    if expert_match:
        expert = int(expert_match.group(1))
    else:
        # A tensor named ffn_*_exps is a packed expert-axis tensor and is split
        # below. A tensor without either marker is a shared/non-expert tensor.
        if "_exps" not in info.name and ".exps" not in info.name and "experts" not in info.name:
            return None
        expert = None
    return int(layer_match.group(1)), expert, f"ffn_{projection_match.group(1)}.weight"


def metadata_int(metadata: dict[str, object], *keys: str) -> int | None:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value > 0:
            return value
    return None


def infer_geometry(
    metadata: dict[str, object],
    infos: Iterable[TensorInfo],
    layer_count: int | None,
    experts_per_layer: int | None,
) -> tuple[int, int]:
    candidates = [(info, tensor_candidate(info)) for info in infos]
    candidates = [(info, candidate) for info, candidate in candidates if candidate]
    if not candidates:
        raise ConversionError("no per-expert gate/up/down tensors were found")
    max_layer = max(candidate[0] for _, candidate in candidates)
    direct_experts = [candidate[1] for _, candidate in candidates if candidate[1] is not None]
    packed_experts = [info.dimensions[-1] for info, candidate in candidates if candidate[1] is None]
    layers = layer_count or metadata_int(metadata, "llama.block_count", "deepseek.block_count") or max_layer + 1
    experts = (
        experts_per_layer
        or metadata_int(metadata, "llama.expert_count", "deepseek.expert_count")
        or (max(direct_experts) + 1 if direct_experts else None)
        or (packed_experts[0] if packed_experts else None)
    )
    if not layers or not experts:
        raise ConversionError("unable to infer layer/expert geometry; pass both CLI values")
    if max_layer >= layers:
        raise ConversionError(f"tensor layer {max_layer} exceeds configured layer count {layers}")
    if packed_experts and any(value != experts for value in packed_experts):
        raise ConversionError("packed tensors disagree with experts-per-layer")
    if direct_experts and max(direct_experts) >= experts:
        raise ConversionError("direct expert id exceeds experts-per-layer")
    return layers, experts


def build_groups(
    source: Path,
    infos: Iterable[TensorInfo],
    data_start: int,
    experts_per_layer: int,
    expert_axis: int,
) -> dict[tuple[int, int], ExpertGroup]:
    groups: dict[tuple[int, int], ExpertGroup] = {}
    for info in infos:
        candidate = tensor_candidate(info)
        if not candidate:
            continue
        layer, direct_expert, canonical_name = candidate
        if info.block_elements == 0:
            raise ConversionError(
                f"expert tensor {info.name!r} uses unsupported GGML type {info.tensor_type}"
            )
        if direct_expert is None:
            axis = expert_axis if expert_axis >= 0 else len(info.dimensions) + expert_axis
            if axis != len(info.dimensions) - 1:
                raise ConversionError(
                    f"packed tensor {info.name!r} needs the expert axis to be last "
                    "for a contiguous slice"
                )
            if info.dimensions[axis] != experts_per_layer:
                raise ConversionError(f"packed tensor {info.name!r} has the wrong expert count")
            if info.byte_length % experts_per_layer:
                raise ConversionError(f"packed tensor {info.name!r} cannot be split evenly")
            per_expert = info.byte_length // experts_per_layer
            if per_expert % info.block_bytes:
                raise ConversionError(f"packed tensor {info.name!r} splits across quant blocks")
            expert_range = range(experts_per_layer)
        else:
            per_expert = info.byte_length
            expert_range = (direct_expert,)

        for expert in expert_range:
            key = (layer, expert)
            group = groups.setdefault(key, ExpertGroup(layer, expert, []))
            if any(tensor.name == canonical_name for tensor in group.tensors):
                raise ConversionError(f"duplicate {canonical_name} for layer {layer}, expert {expert}")
            offset = data_start + info.relative_offset + expert * per_expert
            group.tensors.append(TensorSlice(offset, per_expert, info.tensor_type, canonical_name))
    for group in groups.values():
        group.tensors.sort(key=lambda tensor: (tensor.name != "ffn_gate.weight", tensor.name))
    return groups


def parse_hot_list(path: Path) -> dict[tuple[int, int], int]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("experts", data.get("hot_experts", data))
        if isinstance(data, dict):
            rows = []
            for key, rank in data.items():
                layer, expert = (int(part) for part in re.split(r"[:,/]", key))
                rows.append((layer, expert, int(rank)))
        else:
            rows = []
            for rank, item in enumerate(data):
                if isinstance(item, dict):
                    rows.append((int(item["layer"]), int(item["expert"]), int(item.get("rank", rank))))
                else:
                    rows.append((int(item[0]), int(item[1]), rank))
    else:
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.lower().startswith("layer"):
                continue
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 2:
                raise ConversionError(f"invalid hot-list row: {line!r}")
            rows.append((int(parts[0]), int(parts[1]), int(parts[2]) if len(parts) > 2 else len(rows)))
    result: dict[tuple[int, int], int] = {}
    for layer, expert, rank in rows:
        if not 0 <= rank <= UINT32_MAX:
            raise ConversionError("hot-list ranks must fit in uint32")
        result[(layer, expert)] = rank
    return result


def fnv1a(name: str) -> int:
    value = 0xCBF29CE484222325
    for byte in name.encode():
        value = ((value ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
    return value


def block_layout(group: ExpertGroup) -> BlockLayout:
    names = b"".join(tensor.name.encode() for tensor in group.tensors)
    names_start = BLOCK_HEADER_BYTES + TENSOR_DESC_BYTES * len(group.tensors)
    data_cursor = align_up(names_start + len(names), 64)
    descriptors: list[LayoutDescriptor] = []
    name_cursor = names_start
    for tensor in group.tensors:
        data_cursor = align_up(data_cursor, 64)
        encoded_name = tensor.name.encode()
        descriptors.append(
            LayoutDescriptor(
                fnv1a(tensor.name),
                data_cursor,
                tensor.byte_length,
                name_cursor,
                len(encoded_name),
                tensor.tensor_type,
            )
        )
        name_cursor += len(encoded_name)
        data_cursor += tensor.byte_length
    return BlockLayout(tuple(descriptors), names, data_cursor, align_up(data_cursor, ALIGNMENT))


def copy_range(source: BinaryIO, destination: BinaryIO, offset: int, length: int) -> None:
    source.seek(offset)
    remaining = length
    while remaining:
        chunk = source.read(min(1024 * 1024, remaining))
        if not chunk:
            raise ConversionError("source tensor ended during conversion")
        destination.write(chunk)
        remaining -= len(chunk)


def write_block(destination: BinaryIO, source: BinaryIO, group: ExpertGroup, layout: BlockLayout) -> None:
    header = struct.pack(
        "<8I4Q",
        BLOCK_MAGIC,
        BLOCK_HEADER_BYTES,
        group.layer,
        group.expert,
        len(group.tensors),
        0,
        group.cluster_rank,
        0,
        TENSOR_DESC_BYTES * len(group.tensors),
        len(layout.names),
        layout.payload_end,
        layout.block_bytes,
    )
    destination.write(header)
    for descriptor in layout.descriptors:
        destination.write(
            struct.pack(
                "<QQQIIIIQQQ",
                descriptor.name_hash,
                descriptor.data_offset,
                descriptor.byte_length,
                descriptor.name_offset,
                descriptor.name_length,
                descriptor.tensor_type,
                0,
                0,
                0,
                0,
            )
        )
    destination.write(layout.names)
    current = BLOCK_HEADER_BYTES + TENSOR_DESC_BYTES * len(group.tensors) + len(layout.names)
    if align_up(current, 64) > current:
        destination.write(b"\0" * (align_up(current, 64) - current))
    current = align_up(current, 64)
    for tensor, descriptor in zip(group.tensors, layout.descriptors):
        if descriptor.data_offset > current:
            destination.write(b"\0" * (descriptor.data_offset - current))
            current = descriptor.data_offset
        copy_range(source, destination, tensor.source_offset, tensor.byte_length)
        current += tensor.byte_length
    if layout.block_bytes > current:
        destination.write(b"\0" * (layout.block_bytes - current))


def make_header(
    flags: int,
    layer_count: int,
    experts_per_layer: int,
    total_tensors: int,
    index_bytes: int,
    data_offset: int,
    file_bytes: int,
) -> bytes:
    header = bytearray(HEADER_BYTES)
    header[: len(MAGIC)] = MAGIC
    struct.pack_into("<IIIII", header, 16, 1, HEADER_BYTES, flags, ALIGNMENT, layer_count)
    struct.pack_into("<I", header, 36, experts_per_layer)
    struct.pack_into("<QQQQQ", header, 40, total_tensors, layer_count * experts_per_layer,
                     HEADER_BYTES, index_bytes, data_offset)
    struct.pack_into("<Q", header, 80, file_bytes)
    return bytes(header)


def write_ftw1(
    source_path: Path,
    output_path: Path,
    layer_count: int,
    experts_per_layer: int,
    groups: dict[tuple[int, int], ExpertGroup],
    hot_ranks: dict[tuple[int, int], int],
) -> tuple[int, int]:
    slot_count = layer_count * experts_per_layer
    index_bytes = slot_count * INDEX_ENTRY_BYTES
    data_offset = align_up(HEADER_BYTES + index_bytes, ALIGNMENT)
    index = bytearray(index_bytes)
    physical_groups = []
    for group in groups.values():
        group.cluster_rank = hot_ranks.get((group.layer, group.expert), UINT32_MAX)
        physical_groups.append(group)
    physical_groups.sort(
        key=lambda group: (
            0 if group.cluster_rank != UINT32_MAX else 1,
            group.cluster_rank,
            group.layer,
            group.expert,
        )
    )

    total_tensors = sum(len(group.tensors) for group in physical_groups)
    flags = FTW1_FLAG_HOT_CLUSTERED if hot_ranks else 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with source_path.open("rb") as source, output_path.open("wb+") as destination:
        destination.write(make_header(flags, layer_count, experts_per_layer, 0, index_bytes,
                                      data_offset, data_offset))
        destination.write(index)
        destination.write(b"\0" * (data_offset - HEADER_BYTES - index_bytes))
        cursor = data_offset
        for group in physical_groups:
            layout = block_layout(group)
            if destination.tell() != cursor:
                raise ConversionError("internal FTW1 cursor mismatch")
            write_block(destination, source, group, layout)
            entry_offset = (group.layer * experts_per_layer + group.expert) * INDEX_ENTRY_BYTES
            struct.pack_into(
                "<QQQIIIII",
                index,
                entry_offset,
                cursor,
                layout.block_bytes,
                layout.payload_end,
                len(group.tensors),
                group.layer,
                group.expert,
                group.cluster_rank,
                1 if hot_ranks else 0,
            )
            cursor += layout.block_bytes
        destination.seek(0)
        destination.write(make_header(flags, layer_count, experts_per_layer, total_tensors,
                                      index_bytes, data_offset, cursor))
        destination.seek(HEADER_BYTES)
        destination.write(index)
        destination.flush()
    return cursor, len(physical_groups)


def convert(args: argparse.Namespace) -> int:
    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    metadata, infos, data_start = parse_gguf(source)
    layers, experts = infer_geometry(metadata, infos, args.layer_count, args.experts_per_layer)
    groups = build_groups(source, infos, data_start, experts, args.expert_axis)
    hot_ranks = parse_hot_list(Path(args.hot_list)) if args.hot_list else {}
    for layer, expert in hot_ranks:
        if layer >= layers or expert >= experts:
            raise ConversionError(f"hot-list expert {(layer, expert)} is outside the model geometry")
    if not groups:
        raise ConversionError("no expert groups were assembled")
    if args.dry_run:
        print(f"GGUF tensors: {len(infos)}; expert groups: {len(groups)}; geometry: {layers}x{experts}")
        return 0
    file_bytes, group_count = write_ftw1(source, output, layers, experts, groups, hot_ranks)
    print(f"FTW1: {output}")
    print(f"  geometry: {layers} layers x {experts} experts")
    print(f"  populated expert blocks: {group_count}")
    print(f"  file bytes: {file_bytes:,}")
    print(f"  alignment: {ALIGNMENT} bytes")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="source GGUF file")
    parser.add_argument("output", help="destination FTW1 file")
    parser.add_argument("--layer-count", type=int, help="override inferred layer count")
    parser.add_argument("--experts-per-layer", type=int, help="override inferred expert count")
    parser.add_argument(
        "--expert-axis",
        type=int,
        default=-1,
        help="packed GGUF expert axis; only the last axis is physically contiguous (default: -1)",
    )
    parser.add_argument("--hot-list", help="JSON/CSV list of hot (layer,expert[,rank]) entries")
    parser.add_argument("--dry-run", action="store_true", help="inspect input without writing FTW1")
    return parser


def main() -> int:
    try:
        return convert(build_parser().parse_args())
    except (ConversionError, OSError, ValueError, struct.error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
