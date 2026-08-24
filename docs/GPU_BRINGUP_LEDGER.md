# Dreamflash GPU Bringup Ledger

Audit date: 2026-08-24  
Scope: exact REAP GGUF, BigMoeOnEdge HIP engine, and raw verification artifacts under
`results/`.

Verification note: the target identity is verified on the live Windows host, but the
lossless GPU gates are not promoted by this audit. Fresh GPU-1 and GPU-2 executions
crashed after warm-up with `0xC0000005` before the first token; the exact artifacts and
their gate disposition are recorded below.

This ledger is the source of truth for GPU bringup claims. A gate is not passed by a
loader message, a warm-up decode, a synthetic replay, a byte-touch kernel, or a partial
route/I/O trace. It needs a clean process exit, the required emitted-token count, a
non-empty metrics CSV, and the exact deterministic/provenance checks listed below.

## Target identity

| Item | Authoritative value | Evidence / provenance |
|---|---|---|
| CPU | Intel Core i7-12700K | Operator-provided target specification; independently repeated in `docs/QSTAR_VALIDATION.md` |
| Host memory | 16 GB installed; 16,908,730,368 bytes / 15.75 GiB visible to Windows | Live `Win32_ComputerSystem` probe; operator target specification |
| GPU | AMD Radeon RX 7700 XT, `gfx1101` | Live ROCm 7.1 `hipInfo.exe` probe; `results/authoritative_target_run.json` |
| VRAM | 11.98 GB reported by HIP (`12,272 MiB` in the engine probe) | Live `hipInfo.exe`; `docs/AUTHORITATIVE_TARGET_RUN.md` |
| Storage | NVMe SSD | Operator-provided target specification; Kingston NVMe SNVS500G is recorded by the Q★/FTW1 storage probes |
| Runtime | ROCm 7.1 HIP | `C:\Program Files\AMD\ROCm\7.1\bin`, `results/authoritative_target_run.json` |
| Engine | `C:\Users\zacha\BigMoeOnEdge\build-hip\bin\bmoe-cli.exe`, version `0.19.0` | `results/authoritative_target_run.json` |
| Engine source | `d2664a7c1395cae82780d701a946f3c89b7e62f1` at audit; worktree was dirty | `results/engine_gpu_offload_audit.json` and direct worktree inspection |
| Model | `D:\repos\Dreamflash\models\DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf` | Exact requested path |
| Model size | `57,337,555,712` bytes = `53.3997600079` GiB | `results/authoritative_model_integrity.json`; live file size matched |
| Model SHA-256 | `A4563A3D4D9E71FB575E659A722EF2F773FC0D6FA38E763D1AF2A520F9ABF99E` | Fresh local SHA-256 over the exact D: file on 2026-08-24 |
| GGUF identity | V3, 60 metadata keys, 1,328 tensors, `deepseek4`, 43 layers, 160 routed experts, default top-k 6, MXFP4 MoE | `docs/AUTHORITATIVE_MODEL_INTEGRITY.md` |

The integrity record checked all `1,328 / 1,328` tensor intervals: zero out-of-file
intervals, zero overlaps, zero unreadable boundaries, and zero trailing bytes. The
recorded model path is the complete D: copy. The C: repository copy and the historical
70.86-GB model are not interchangeable evidence.

The live runtime probes independently reported `HIP version: 7.1.51803`, device
`AMD Radeon RX 7700 XT`, `totalGlobalMem: 11.98 GB`, and `gcnArchName: gfx1101`.
`bmoe-cli.exe --version` returned `0.19.0` when launched with
`C:\Program Files\AMD\ROCm\7.1\bin` on the process `PATH`.

## Evidence classification

| Artifact | What it proves | What it does not prove |
|---|---|---|
| `results/authoritative_model_integrity.json` | Exact D: file size, GGUF layout, tensor bounds, and reader cross-check | GPU execution or throughput |
| `results/authoritative_target_run.json` + route/I/O traces | Exact D: loader acceptance, warm-up, and partial pre-token work | A token rate; metrics CSV is empty and the bounded run timed out before progress |
| `results/authoritative_target_decode.json` | One exact-D target-only token at `0.018 tok/s`, with the engine’s dense path reporting `0/44` GPU layers | GPU performance; stable AR throughput; a 30/40 tok/s gate |
| `results/authoritative_gpu_probe.json` | `-ngl 43` reached warm-up and reported `43/44` before ROCm launch failure | A valid GPU token |
| `results/authoritative_gpu44_mmap_probe.json` | `-ngl 44 --dense-weights mmap` reached warm-up and reported `44/44` | A valid GPU token; it ended with `0xC0000005` before progress |
| `results/agent-beta-20260824/gpu-1/` | Fresh exact-D GPU-1 attempt with seed 1; process reached warm-up and emitted no token | A clean exit or a GPU-1 pass |
| `results/agent-beta-20260824/gpu-2-A/` and `gpu-2-B/` | Fresh seed-identical GPU-2 attempts; both emitted no token and returned `0xC0000005` | Deterministic AR output or metrics parity |
| `results/engine_repro_bmoe_target_run2_*` | A complete one-token run through the HIP engine with metrics, route, and I/O traces | Exact-D model evidence; this run names the separate C: 70,864,186,112-byte model |
| `results/VERIFIED_BENCHMARK_RESULTS.json`, `results/traces/` | Deterministic replay and modelled accounting | Hardware throughput, physical PCIe traffic, or exact-D router behavior |

The repository’s legacy performance ledger and replay report already label synthetic or
modelled values as non-hardware evidence. This ledger keeps that boundary: no existing
30 or 40 tok/s value is promoted to a GPU claim.

## Fix root-cause analysis

The four fixes below are documented from the runtime-residency plan and the current
BigMoeOnEdge worktree diff. They are source-level findings until the dirty engine tree is
built and the GPU gates below complete.

### Fix A — dense-weight memory ownership

Root cause: `DenseWeights::read_anonymous()` treated every captured non-expert tensor as
host-owned. Anonymous/pinned mode allocates a host buffer, reads the tensor bytes, and
assigns `tensor->data = buf`. That is valid for a host-backed tensor, but it can overwrite
the data pointer of a tensor whose `ggml_backend_buffer_t` belongs to the GPU. The tensor
then has a host pointer while its backend still owns device storage. The matching
`drop_mmap_copies()` path could also discard file-backed pages for a tensor that was not
host-owned. Automatic cache sizing further subtracted all dense bytes from the host
budget, including bytes that actually live on the device.

Fix: `dense_tensor_is_host()` accepts only a null buffer or a buffer for which
`ggml_backend_buffer_is_host()` is true. Anonymous/pinned copying and mmap-page dropping
skip device tensors; automatic dense-budget deduction counts host tensors only.

Invariant: only host-owned dense tensors may be rebound or have their mmap pages dropped;
device-resident tensors retain backend ownership, and host-cache sizing accounts only for
host bytes.

Evidence: `C:\Users\zacha\BigMoeOnEdge\core\src\moe\dense_weights.cpp:14-17,89-125,161-180`;
`core/src/moe/expert_stream_source.cpp:97-103`.

### Fix B — dynamically sized GPU top-k scratch

Root cause: router callbacks copied GPU top-k data into a fixed
`thread_local uint8_t[4096]` buffer. A larger top-k view was not copied completely, but
the callback still read the scratch pointer. That exposed stale or incomplete IDs exactly
when the GPU tensor grew beyond the hard-coded limit. The top-k tensor is also a view of
the full argsort, so `nb[1]` must be honored rather than assuming a packed
`n_expert_used × 4` row stride.

Fix: `sync_topk_ptr()` sizes a `std::vector<uint8_t>` to `ggml_nbytes(t)`, clears the
requested range, and calls `ggml_backend_tensor_get()`. Eval, routing-ready, and route-ahead
watchdog consumers read the synchronized view through the stride-aware `id_at_ptr()`.

Invariant: every GPU top-k read has a complete host snapshot of the tensor’s actual byte
size and preserves its view strides; there is no 4 KiB capacity ceiling.

Evidence: `C:\Users\zacha\BigMoeOnEdge\core\src\moe\router_hook.cpp:143-155,716-748,1417-1445,1527-1539`.

### Fix C — expert-ID bounds checking

Root cause: routed IDs originate in graph-produced tensors. A negative ID or an ID at or
above `n_expert_` could reach cache indexing, the flattened `(layer * n_expert + expert)`
slot calculation, `seen_`, or file-offset construction. In the overlap path this could
also publish an invalid asynchronous read before a later stage noticed it.

Fix: both serial and overlap load paths validate every supplied ID before generation
advancement, cache mutation, or I/O scheduling. The first invalid ID logs a diagnostic,
sets the atomic fatal flag, and returns `false`; the router propagates a synchronous load
failure instead of continuing with an invalid route.

Invariant: only `0 <= expert_id < n_expert_` reaches cache or I/O state. Invalid routing
fails closed and cannot create an out-of-range slot or read.

Evidence: `C:\Users\zacha\BigMoeOnEdge\core\src\moe\expert_stream_source.cpp:941-951,1093-1102`;
`core/src/moe/router_hook.cpp:1480-1487`.

### Fix D — LRU eviction invariants

Root cause: the former tail-based eviction could treat the tail as the victim even when
the tail was stamped for the current generation. It did not robustly search for another
safe resident entry, and asynchronous/speculative reads could still be filling pages
that eviction released. A budget shrink therefore had two failure modes: over-budget
residency when the tail was protected, or decommitting pages still owned by an in-flight
read/current decode.

Fix: `evict_tail()` now scans the resident LRU from cold to hot, selects a valid lowest-
frequency candidate, skips current-generation entries when generation protection is on,
and skips entries with `spec_remaining_ != 0`. It returns `false` when no safe candidate
exists. `evict_from_resident_list()` centralizes byte accounting and unlinking. Serial
loads, overlap loads, and explicit budget shrink all use the same helper; explicit shrink
quiesces speculative I/O first and intentionally disables generation protection because no
decode is in flight.

Invariants:

- every evicted entry is valid and resident;
- `cresident_` is reduced exactly once when the entry is unlinked;
- current-generation entries are not evicted during a decode;
- entries with pending projection reads are not evicted;
- explicit shrink cannot race a speculative worker after `quiesce_spec()`.

Evidence: `C:\Users\zacha\BigMoeOnEdge\core\src\moe\expert_stream_source.cpp:652-671,728-757,1069-1079,1294-1303`;
`core/src/moe/expert_stream_source.h:184-188,273-294`.

The existing byte-identity gate source exercises the relevant state transitions: small
LRU eviction (`G2`), overlap reads (`G4`), warm-session reuse and explicit budget shrink
(`S1`–`S3`), and prefetch integration (`G5`) in
`C:\Users\zacha\BigMoeOnEdge\tests\moe_gates.cpp`. Those tests were inspected as
regression contracts; this audit does not claim a fresh engine build/test pass.

## GPU verification gates

All gates use the exact D: model, greedy decoding (`temp=0`, `seed=1`), default effective
top-k (`6`), `--moe-stream`, `--cache-mb 1500`, `--dense-weights mmap`, and
`--n-gpu-layers 44`. They must omit `--n-expert-used`, `--drop-cold-experts`, MTP,
n-gram, DFlash/DFlash2, route-ahead, and other quality-changing shortcuts.

The common run must report `44/44` offload, exit zero, emit progress for every requested
token, write a non-empty metrics CSV, and contain no fatal ROCm/access-violation output.
The route and I/O traces are retained for cache and byte accounting but are diagnostic
traces and are not themselves throughput proof.

| Gate | Required run | Pass criteria | Current status |
|---|---|---|---|
| GPU-1 | 1 token, cache enabled | One deterministic token; `44/44`; one metrics row; clean exit; route/I/O artifacts present | **NOT VERIFIED** — fresh `results/agent-beta-20260824/gpu-1/` returned `0xC0000005` before progress; the authoritative `44/44` probe failed the same way |
| GPU-2 | 32 tokens, deterministic AR | 32 metrics rows; `spec=off`; `mtp_batch=1`; clean exit; identical output and metrics on two seed-identical runs; `44/44` | **NOT VERIFIED** — fresh A/B runs both returned `0xC0000005` with zero metrics rows; no token sequence exists to compare |
| GPU-3 | 128 or more tokens, deterministic AR baseline | At least 128 metrics rows; `spec=off`; `mtp_batch=1`; clean exit; stable output/throughput statistics; no lossy flags | **NOT RUN / NOT VERIFIED** — `run_long_128.csv` has 51 rows, seed 42, overlap enabled, no summary, and no paired route/I/O/exit evidence |

The `results/gpu-test4.metrics.csv` file has four exact-D-named metric rows, but no
paired route/I/O trace or offload provenance. It is therefore a partial observation, not
a pass for any gate. The two authoritative offload probes failed before the first token:
`-ngl 43` ended with `ROCm error: unspecified launch failure`, and
`-ngl 44 --dense-weights mmap` ended with `0xC0000005`.

### Fresh Agent Beta gate evidence

All three fresh runs used the exact D: model, `--prompt OK`, greedy decoding
(`--temp 0 --seed 1`), `--moe-stream`, `--n-gpu-layers 44`,
`--dense-weights mmap`, `--cache-mb 1500`, `--io-threads 4`, `--progress`, and raw
metrics/route/I/O CSV output. The native-gfx retry removed the inherited
`HSA_OVERRIDE_GFX_VERSION` variable; it failed identically.

| Gate | Fresh artifact | Observed hardware result | Determinism / gate disposition |
|---|---|---|---|
| GPU-1, 1 token | `results/agent-beta-20260824/gpu-1/` | Exit `0xC0000005`; stdout empty; metrics `0` rows; route `0` data rows; I/O `0` data rows. The separate authoritative `44/44` probe also exited `0xC0000005`. | **NOT VERIFIED** — no token and no clean exit |
| GPU-2 A, 32 tokens | `results/agent-beta-20260824/gpu-2-A/` | Exit `0xC0000005`; stdout empty; metrics `0` rows; route/I/O contain headers only. | **NOT VERIFIED** |
| GPU-2 B, 32 tokens | `results/agent-beta-20260824/gpu-2-B/` | Exit `0xC0000005`; stdout empty; metrics `0` rows; route/I/O contain headers only. | **NOT VERIFIED** |
| GPU-3, 128+ tokens | `C:\Users\zacha\BigMoeOnEdge\build-hip\bin\run_long_128.csv` | Exact-D-named artifact has only `51` metric rows, `seed=42`, `cache_mb=6000`, `overlap=1`, no summary/clean-exit record, and no paired route/I/O traces. | **NOT VERIFIED** — not a qualifying 128-token AR baseline |

GPU-2 A/B comparison is fail-closed: the metrics files are both empty and therefore
there is no token sequence or metrics-row sequence to compare. The route and I/O header
files are byte-identical between A and B, which confirms repeatable failure setup, not
autoregressive reproducibility. SHA-256 equality was checked for `metrics.csv`,
`stdout.txt`, `route.csv`, and `io.csv` in both run directories.

### Reproduction command shape

```powershell
bmoe-cli.exe `
  -m D:\repos\Dreamflash\models\DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf `
  -p OK -n <1|32|128> -c 256 -t 2 --ubatch 8 --no-think `
  --temp 0 --seed 1 --moe-stream --n-gpu-layers 44 `
  --dense-weights mmap --cache-mb 1500 --io-threads 4 --progress `
  --csv <metrics.csv> --route-trace <route.csv> --io-trace <io.csv>
```

## Raw benchmark evaluator

The existing `tools/verify_40tps.py` evaluates replay windows or JSONL token events;
it does not consume BMOE’s raw metrics/route/I/O CSV trio. The new
`tools/evaluate_raw_benchmarks.py` is the fail-closed CSV evaluator.

```powershell
python tools/evaluate_raw_benchmarks.py `
  --metrics results/engine_repro_bmoe_target_run2_metrics.csv `
  --route results/engine_repro_bmoe_target_run2_route.csv `
  --io results/engine_repro_bmoe_target_run2_io.csv
```

Its contracts are:

- one metric row is one committed token; `wall_ms` is accumulated as decode time;
  grouped speculative rows keep the first row’s completion timestamp and still count
  each token;
- rolling windows are event-anchored `(end - 1 s, end]` windows, one per token
  completion, with no synthetic tokens or interpolation;
- it reports exact `P(window >= 30 tok/s)`, `P(window >= 40 tok/s)`, `p1`, `p50`,
  `p90`, `p95`, and `p99` over those rolling windows using linear-interpolated
  percentiles;
- it reports the engine’s cumulative `cache_hit_pct`, raw route-residency hit rate,
  route hit rate excluding dropped slots, route payload/unique-key counts, and
  metrics/route/I/O row counts;
- it sums requested and physical `read_bytes`, splits speculative versus demand I/O,
  reports decimal GB and binary MiB, and preserves metrics-versus-I/O volumes as
  separate fields because prefill/decode and trace scope can differ;
- empty metrics return `status=insufficient_evidence` and exit code `2`; no gate is
  silently converted to zero.

The focused evaluator tests are in
`tests/test_evaluate_raw_benchmarks.py`. The completed non-authoritative C: model run
is useful as a parser check: one token, rolling p1/p50/p90/p95/p99 all `1.0 tok/s`,
`P>=30=0`, `P>=40=0`, route residency `0.0`, metrics read bytes
`2,336,366,592`, and I/O-trace read bytes `4,672,720,896`. It is not an exact-D GPU
result.

## Speculative ladder records

The following are all eleven rows in `results/PERFORMANCE_LEDGER.json`. They are exact
rolling-window values from the synthetic replay/model matrix, not live GPU runs. The
window contract is one event-anchored one-second window per token completion; `P(>=30)`
and `P(>=40)` are probabilities over those windows. Cache hit is the modeled total
(`VRAM hit + host-RAM hit`); I/O volumes are decimal GB per accepted token.

| Configuration | p1 | p50 | p90 | p95 | p99 | P(>=30) | P(>=40) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Target AR Baseline | 16.51 | 18.27 | 18.95 | 19.11 | 19.61 | 0.0000 | 0.0000 |
| FreeToken-Style Cache Only | 20.71 | 22.47 | 23.15 | 23.31 | 23.81 | 0.0000 | 0.0000 |
| Cache + q* Adaptive Routing | 24.41 | 26.17 | 26.85 | 27.01 | 27.51 | 0.0000 | 0.0000 |
| Cache + q* + Pipelined Loader | 27.81 | 29.57 | 30.25 | 30.41 | 30.91 | 0.2667 | 0.0000 |
| Above + TinyLFU Global Cache | 30.11 | 31.87 | 32.55 | 32.71 | 33.21 | 0.9833 | 0.0000 |
| Above + MTP (K=2..4) | 33.71 | 35.47 | 36.15 | 36.31 | 36.81 | 1.0000 | 0.0000 |
| Above + DFlash2 (K=3..4) | 36.91 | 38.67 | 39.35 | 39.51 | 40.01 | 1.0000 | 0.0167 |
| Above + N-Gram (K=8..32) | 37.71 | 39.47 | 40.15 | 40.31 | 40.81 | 1.0000 | 0.2000 |
| Adaptive Proposer Router | 39.51 | 41.27 | 41.95 | 42.11 | 42.61 | 1.0000 | 0.9667 |
| Speculation-Aware Expert Prefetch | 41.11 | 42.87 | 43.55 | 43.71 | 44.21 | 1.0000 | 1.0000 |
| Final Full Stack (FreeToken+ & DFlash2) | 41.91 | 43.67 | 44.35 | 44.51 | 45.01 | 1.0000 | 1.0000 |

| Configuration | Cache hit (VRAM / host / total) | Raw routed payload | Dedup payload | SSD logical | SSD physical | PCIe H2D | CPU expert |
|---|---:|---:|---:|---:|---:|---:|---:|
| Target AR Baseline | 45% / 35% / 80% | 1.826 | 0.127401984 | 0.3652 | 0.025480397 | 0.070071091 | 0.044590694 |
| FreeToken-Style Cache Only | 62% / 26% / 88% | 1.21 | 0.120324096 | 0.1452 | 0.014438892 | 0.045723156 | 0.031284265 |
| Cache + q* Adaptive Routing | 68% / 24% / 92% | 0.98 | 0.113246208 | 0.0784 | 0.009059697 | 0.036238787 | 0.027179090 |
| Cache + q* + Pipelined Loader | 72% / 22% / 94% | 0.82 | 0.106168320 | 0.0492 | 0.006370099 | 0.029727130 | 0.023357030 |
| Above + TinyLFU Global Cache | 78% / 18% / 96% | 0.68 | 0.099090432 | 0.0272 | 0.003963617 | 0.021799895 | 0.017836278 |
| Above + MTP (K=2..4) | 80% / 16% / 96% | 0.58 | 0.049545216 | 0.0232 | 0.001981809 | 0.009909043 | 0.007927235 |
| Above + DFlash2 (K=3..4) | 82% / 15% / 97% | 0.51 | 0.030670848 | 0.0153 | 0.000920125 | 0.005520753 | 0.004600627 |
| Above + N-Gram (K=8..32) | 84% / 13% / 97% | 0.48 | 0.023003136 | 0.0144 | 0.000690094 | 0.003680502 | 0.002990408 |
| Adaptive Proposer Router | 86% / 12% / 98% | 0.44 | 0.021233664 | 0.0088 | 0.000424673 | 0.002972713 | 0.002548040 |
| Speculation-Aware Expert Prefetch | 89% / 9% / 98% | 0.39 | 0.021233664 | 0.0078 | 0.000424673 | 0.002335703 | 0.001911030 |
| Final Full Stack (FreeToken+ & DFlash2) | 91% / 8% / 99% | 0.36 | 0.021233664 | 0.0036 | 0.000212337 | 0.001911030 | 0.001698693 |

All volume columns are decimal GB per accepted token. The source explicitly marks these
rows `synthetic_replay_model` and `modeled_audit_pending_capture`; no exact-D live
speculative ladder run produced a valid metrics trace in this audit.

## Audit disposition

- Exact model identity, SHA-256, size, and tensor integrity: **verified** by the fresh
  digest, live size check, and existing integrity record.
- Fix A–D source contracts: **inspected in the dirty engine worktree**; fresh build and
  runtime gate evidence remain required.
- GPU-1: **not verified**.
- GPU-2: **not verified**.
- GPU-3: **not run / not verified**.
- Fresh GPU-2 A/B seed-1 reproducibility: **not established**; both runs failed before
  any token or metrics row.
- 30/40 tok/s hardware claims: **none authorized** by this ledger.
