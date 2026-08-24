import struct
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONVERTER = ROOT / "tools" / "fast_weight_format" / "convert.py"


def _gguf_string(value: str) -> bytes:
    encoded = value.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def _write_minimal_gguf(path: Path) -> None:
    metadata = _gguf_string("general.alignment") + struct.pack("<II", 4, 32)
    tensor_info = (
        _gguf_string("blk.0.ffn_gate_exps.weight")
        + struct.pack("<IQQIQ", 2, 32, 2, 8, 0)
    )
    prefix = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1) + metadata + tensor_info
    data_offset = (len(prefix) + 31) & ~31
    # Two Q8_0 blocks, one block per expert in [input, expert] layout.
    block = struct.pack("<e", 1.0) + bytes([1] * 32)
    path.write_bytes(prefix + bytes(data_offset - len(prefix)) + block + block)


def test_converter_splits_combined_experts_into_aligned_blocks(tmp_path: Path) -> None:
    source = tmp_path / "input.gguf"
    output = tmp_path / "output.ftw"
    _write_minimal_gguf(source)

    result = subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            str(source),
            str(output),
            "--layer-count",
            "1",
            "--experts-per-layer",
            "2",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    raw = output.read_bytes()
    assert raw[:16].rstrip(b"\0") == b"DREAMFLASH-FTW1"
    index_offset = struct.unpack_from("<Q", raw, 56)[0]
    data_offset = struct.unpack_from("<Q", raw, 72)[0]
    assert data_offset % 4096 == 0

    offsets = []
    for expert in range(2):
        entry = index_offset + expert * 64
        block_offset, block_bytes = struct.unpack_from("<QQ", raw, entry)
        assert block_offset % 4096 == 0
        assert block_bytes % 4096 == 0
        offsets.append((block_offset, block_bytes))

    assert offsets[0][0] < offsets[1][0]
    block_offset, _ = offsets[0]
    magic, header_bytes, layer, expert, tensor_count = struct.unpack_from(
        "<5I", raw, block_offset
    )
    assert (magic, header_bytes, layer, expert, tensor_count) == (
        0x314B4C42,
        64,
        0,
        0,
        1,
    )
