# Authoritative model integrity

This audit covers only the exact requested file:

`D:\repos\Dreamflash\models\DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf`

The model was not modified and no alternate model file was used for the binary
checks. The complete machine-readable record, including every tensor interval,
is [results/authoritative_model_integrity.json](../results/authoritative_model_integrity.json).

## Exact file and manifest

| Check | Exact result |
|---|---:|
| File size | `57,337,555,712` bytes |
| File size | `53.3997600079` GiB |
| Repository manifest entry | `MODEL_FILES["flash_reap_gguf"]` in `tools/model_downloader.py` |
| Manifest filename match | `true` |
| Manifest declared size | `57,337,555,712` bytes |
| Manifest size match | `true` |

## GGUF header and layout

| Field | Exact result |
|---|---:|
| Magic | `GGUF` (`47 47 55 46`, hex `47475546`) |
| Version | `3` |
| Tensor count | `1,328` |
| Metadata count | `60` |
| Metadata end (exclusive) | `5,249,019` |
| Tensor-info table end (exclusive) | `5,334,716` |
| Alignment | `32` bytes (default; no `general.alignment` key is present) |
| Data offset | `5,334,720` |
| Padding before tensor data | `4` bytes |
| Maximum tensor end (exclusive) | `57,337,555,712` |
| Maximum tensor end (inclusive) | `57,337,555,711` |
| Bytes after maximum tensor end | `0` |

The data offset is `align(5,334,716, 32) = 5,334,720`. The maximum tensor
end is exactly the file size.

## Tensor-bound validation

Every one of the `1,328` tensor descriptors was parsed and checked using
absolute file intervals `[absolute_start, absolute_end_exclusive)`. Quantized
sizes were derived from the tensor shape and GGML block-size/type-size table;
the first and last byte of every interval were also readable.

| Check | Exact result |
|---|---:|
| Entries checked | `1,328 / 1,328` |
| Out-of-file intervals | `0` |
| Unaligned tensor offsets | `0` |
| Invalid quantized row shapes | `0` |
| Unreadable interval boundaries | `0` |
| Duplicate tensor names | `0` |
| Overlapping intervals | `0` |
| Internal alignment gaps | `88` gaps, `1,764` bytes total |
| Trailing bytes after tensor data | `0` |

Tensor type counts are:

| Type | Count |
|---|---:|
| `F32` | `536` |
| `F16` | `251` |
| `Q8_0` | `366` |
| `Q2_K` | `43` |
| `IQ2_XXS` | `86` |
| `I32` | `3` |
| `BF16` | `43` |
| **Total** | **`1,328`** |

## Architecture and expert metadata

The raw GGUF metadata identifies:

- Architecture: `deepseek4`; model name: `Full`; size label: `160x8.4B`.
- File type: ID `38`, `MXFP4 MoE`.
- Blocks/layers: `43`.
- Routed experts: `160`; experts used per token: `6`; shared experts: `1`.
- Expert feed-forward length: `2,048`; expert gating function ID: `4`.
- Expert tensor geometry: `129` tensors (`43` layers × `3` projections).
- `ffn_gate_exps.weight` and `ffn_up_exps.weight`: shape `[4096, 2048, 160]`, `IQ2_XXS` (`86` tensors total).
- `ffn_down_exps.weight`: shape `[2048, 4096, 160]`, `Q2_K` (`43` tensors).
- The tensor-shape expert axis is exactly `160`, matching `deepseek4.expert_count`.

## Independent cross-check

The direct parser was cross-checked against the repository’s `gguf-py`
`GGUFReader` on the same D: path. The reader independently returned data
offset `5,334,720`, tensor count `1,328`, the same type counts, and the same
name/shape/type/size/start offset for every tensor. No layout mismatches were
reported.

JSON validation was performed after writing the report; the JSON parses as one
object and contains all `1,328` tensor-bound entries.
