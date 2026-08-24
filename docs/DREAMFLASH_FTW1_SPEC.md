# DREAMFLASH-FTW1 Fast Weight Format

Status: prototype implemented in `src/ftw1.c`, `include/ftw1.h`, and
`tools/fast_weight_format/convert.py`.

## Purpose

GGUF is a good interchange and mmap format, but expert streaming repeatedly
discovers tensor ranges inside a model-wide tensor table. A routed expert has
at least three projections (gate, up, and down), so a cold expert commonly
requires three independent range reads and three metadata lookups. The seek
fragmentation is especially costly when reads use unbuffered I/O, because every
range must be rounded to the device sector and destination-buffer alignment.

FTW1 makes the streaming unit an expert. One index lookup identifies one
contiguous, 4 KiB-aligned block containing all of that expert's tensors. The
format keeps tensor metadata inside the block so the data path needs no model
wide name-table traversal.

## File layout

All integer fields are little-endian. The file and every expert block use 4096
byte alignment.

| Offset | Size | Field |
|---:|---:|---|
| 0 | 16 | `DREAMFLASH-FTW1` magic, NUL padded |
| 16 | 4 | format version (`1`) |
| 20 | 4 | header size (`4096`) |
| 24 | 4 | flags (`1`: hot-clustered physical order) |
| 28 | 4 | alignment (`4096`) |
| 32 | 4 | layer count |
| 36 | 4 | experts per layer |
| 40 | 8 | total tensor count |
| 48 | 8 | logical expert-slot count (`layers * experts`) |
| 56 | 8 | index offset (`4096`) |
| 64 | 8 | index byte length |
| 72 | 8 | aligned data offset |
| 80 | 8 | final file byte length |
| 88–4095 | 4008 | reserved, zero-filled |

The index is a row-major array with one 64-byte entry per logical
`(layer, expert)` slot. Empty slots are represented by zero offsets and lengths.
The entry fields at offsets 0, 8, 16, 24, 28, 32, 36, and 40 are respectively:

`block_offset`, `block_bytes`, `payload_bytes`, `tensor_count`, `layer_idx`,
`expert_idx`, `cluster_rank`, and `flags`. The remaining bytes are reserved.

The lookup formula is:

```text
entry = index_offset + (layer_idx * experts_per_layer + expert_idx) * 64
```

The data region starts at the next 4 KiB boundary after the index. Blocks are
written in physical order supplied by the converter, but their logical index
entries are independent of that order. This permits hot-expert clustering
without changing the lookup API.

## Expert block

Every block begins on a 4 KiB boundary and has a 64-byte header:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | block magic `BLK1` (`0x314b4c42` little-endian) |
| 4 | 4 | block header size (`64`) |
| 8 | 4 | layer index |
| 12 | 4 | expert index |
| 16 | 4 | tensor descriptor count |
| 20 | 4 | block flags |
| 24 | 4 | hot-cluster rank (`UINT32_MAX` means unranked) |
| 28 | 4 | reserved |
| 32 | 8 | descriptor table byte length |
| 40 | 8 | name blob byte length |
| 48 | 8 | payload end offset within this block |
| 56 | 8 | padded block byte length |

Descriptors are 64 bytes each. They contain the FNV-1a name hash, data offset,
data length, name offset/length, source GGML tensor type, flags, and reserved
dimension fields. Names are stored once in the block name blob. Tensor payloads
start at 64-byte boundaries after the descriptors and names; the block's final
padding extends to a 4 KiB boundary.

The current converter writes canonical projection names:
`ffn_gate.weight`, `ffn_up.weight`, and `ffn_down.weight`. Additional expert
tensors can use the same descriptor format.

## GGUF conversion

`tools/fast_weight_format/convert.py` parses GGUF v2/v3 tensor metadata and
supports the five DeepSeek-V4-Flash quantized types used by the CPU kernels:

| GGML type | GGUF id | Elements/block | Bytes/block |
|---|---:|---:|---:|
| `Q8_0` | 8 | 32 | 34 |
| `Q2_K` | 10 | 256 | 84 |
| `Q4_K` / `Q4_K_M` | 12 | 256 | 144 |
| `IQ2_XXS` | 16 | 256 | 66 |
| `IQ3_XXS` | 18 | 256 | 98 |

The converter recognizes layer names such as `blk.12.ffn_gate_exps.weight`.
It supports either per-expert tensor names or packed `*_exps` tensors. Packed
tensors are split without re-quantizing when the expert axis is the last,
contiguous axis. A non-contiguous expert axis is rejected rather than silently
reordering quantized bytes. Unrelated F16/F32 model tensors are ignored; an
expert projection in an unsupported type is rejected.

Example:

```powershell
python tools/fast_weight_format/convert.py model.gguf model.ftw `
  --layer-count 43 --experts-per-layer 256 --hot-list hot_experts.json
```

The hot list accepts JSON pairs/objects or CSV rows of `layer,expert[,rank]`.
Ranked experts are written first, then remaining populated experts in layer /
expert order. The logical index still provides constant-time access to either
group.

## Loader contract

`ftw1_open()` validates the magic, version, geometry, index bounds, and data
alignment using the existing `expert_io` backend. `ftw1_lookup_expert()` reads
only the bounded index entry. `ftw1_read_expert_block()` takes an aligned
destination for the fast path and reads the entire block with one request. If a
caller supplies an unaligned destination, the loader uses an aligned temporary
buffer and copies the result, preserving correctness at a performance cost.

`ftw1_block_view_init()` and `ftw1_block_find_tensor()` validate block bounds
before returning descriptor offsets. This makes the loader suitable for both
POSIX `O_DIRECT` and Win32 `FILE_FLAG_NO_BUFFERING` paths.

## Expected streaming effect

For an expert with three projections, the request-count change is:

```text
GGUF cold expert:  3 tensor range reads + 3 range/index decisions
FTW1 cold expert:  1 aligned expert-block read + 1 index decision
```

FTW1 may read a small amount of descriptor and 4 KiB padding overhead, so the
benefit is not assumed to be a fixed percentage. On NVMe devices where the
dominant cost is random-read latency or queue setup, reducing three requests to
one improves service time and leaves more queue depth for adjacent experts. On
large sequential reads, throughput is bounded by the same underlying device
bandwidth and the improvement should be measured rather than promised.

## Benchmarks

Build the CPU benchmark and run the CPU-vs-transfer comparison:

```powershell
cmake --build build --config Release
python tools/benchmark_cpu_vs_transfer.py --type Q4_K_M --rows 256 --cols 4096
```

The comparison reports measured CPU GEMV time and a clearly labeled model for
`PCIe bytes / effective GB/s + GPU launch latency`. The default 24 GB/s and
10 microsecond values are assumptions; pass measured hardware values for a
decision-quality result.

Compare disk layouts on the same host and storage device:

```powershell
python tools/fast_weight_format/benchmark.py `
  --gguf model.gguf --ftw1 model.ftw `
  --experts 0:0,0:1,12:17 --iterations 10
```

The report includes median/p95 wall time, bytes read, and read-operation count
for both layouts. The read-operation count is the format-level metric; the
wall-time result is host/filesystem dependent.

## Versioning and future extensions

Version 1 reserves header, index, block-descriptor, and descriptor-dimension
fields for checksums, compression metadata, sharding, and multi-axis tensor
views. Readers must reject unknown versions and out-of-bounds offsets. A future
version may add per-block checksums or a second index for tensor-name hashes,
but must preserve the rule that a routed expert can be located with one bounded
index read and streamed with one aligned block request.
