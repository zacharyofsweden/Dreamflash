# Dreamflash Speculative Decoding and Performance Audit

**Date:** 2026-08-24  
**Target:** `D:\repos\Dreamflash\models\DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf`  
**Runtime:** `C:\Users\zacha\BigMoeOnEdge`, ROCm 7.1/HIP, AMD RX 7700 XT (`gfx1101`), 12 GiB VRAM, 16 GiB RAM

## Executive decision

BigMoeOnEdge contains the live speculative-decoding and MoE expert-streaming path. Dreamflash contains useful policy, I/O, CPU-kernel, and accounting prototypes, but its FreeToken/q* scheduler, DFlash2 simulator, pass-level dedup accounting, and HIP path are not integrated into the BigMoe runtime.

The exact target model is structurally suitable for pass-level reuse, but the available exact-model route evidence contains only one target-only token. It proves the 258 routed activations and the 1.826095104 GB cold routed payload; it does not measure inter-token overlap, speculative overlap, GPU expert execution, or stable throughput.

The 30/40 tok/s goals therefore remain engineering targets, not current results. The first requirement is a verified raw-GPU baseline with the GPU-1/GPU-2/GPU-3 gates. Speculation should be enabled only after the baseline has exact numerical parity and real production-kernel timing.

## 1. Exact target-model geometry

The GGUF header and tensor metadata were inspected without loading the 57 GB tensor payload into memory:

| Quantity | Exact value |
|---|---:|
| File size | 57,337,555,712 bytes (53.399760 GiB) |
| GGUF version / tensors / metadata KVs | V3 / 1,328 / 60 |
| Architecture | `deepseek4` |
| Transformer layers | 43 |
| Routed experts per layer | 160 |
| Active experts per token | 6 |
| Expert hidden width | 2,048 |
| Routed tensors per layer | gate, up, down |
| Gate/up format and slice | IQ2_XXS / 2,162,688 bytes per expert |
| Down format and slice | Q2_K / 2,752,512 bytes per expert |
| One routed expert across all projections | 7,077,888 bytes = 6.75 MiB |
| Full routed pool | 48,695,869,440 bytes = 45.3515625 GiB |

The cold routed payload for one token is:

```text
43 layers × 6 experts/layer × 7,077,888 bytes/expert
= 1,826,095,104 bytes
= 1.826095104 decimal GB
= 1.700683594 GiB
```

The target GGUF has 129 routed expert tensors (`43 × 3`) and no `shexp` tensors. The `deepseek4` comment in `C:\Users\zacha\BigMoeOnEdge\core\src\moe\arch_registry.cpp:44-51` describes a 256-expert model with an always-on shared expert; that comment does not match this exact 160-expert file. The target-specific header and tensors are authoritative.

The route-trace layer headers report 7,014,382,920 decimal bytes (6.5327 GiB) of dense per-layer data. This is the principal VRAM reservation before allowing room for KV state, scratch, runtime buffers, and a persistent expert cache.

## 2. What is live in BigMoeOnEdge

### N-gram drafting — live and low risk

`C:\Users\zacha\BigMoeOnEdge\core\include\bmoe\ngram_draft.h:25-46` defines longest-suffix prompt lookup with a recent-match tie break. `core/src/engine/ngram_draft.cpp:8-60` implements the bounded scan, conservative low-confidence fallback, and zero-draft abstention.

`core/src/engine/session.cpp:1212-1247` invokes it directly. It reads token history only: no draft model, GPU work, expert read, or draft KV maintenance is added. The verify path still uses the target model, so accepted output remains target-checked.

Current controls are in `core/include/bmoe/config.h:251-296` and `cli/main.cpp:586-596`. The default minimum match is three and the default maximum draft length is three; the production policy should raise the minimum for high-entropy text and allow longer drafts only after target traces show useful acceptance.

### MTP — live, same target model, widened verification

`core/src/engine/session.cpp:239-253` holds the MTP context and counters. `session.cpp:495-617` extends the streamed layer span for the target's `nextn` block, creates the MTP context, and initializes the common speculative driver. The warm-up at `session.cpp:628-639` includes the MTP path so the extra graph is captured before streaming starts.

Generation is in `session.cpp:1218-1231` (draft), `1260-1284` (wide verify), and `1300-1367` (greedy acceptance, accepted-prefix catch-up, target rollback, and MTP acceptance). The target verifies `1 + K` positions in one batch. Rejected MTP tail work is avoided during catch-up, which is important because the draft-side block has its own routed expert demand.

The code comments in `config.h:233-248` correctly warn that batched verification is not byte-identical to single-token execution. The same comments identify the important cost split: most extra bytes come from widened target verification, not from the MTP head itself. The exact split must be confirmed on the target GPU rather than inferred from the comments.

The upstream MTP implementation is `C:\Users\zacha\BigMoeOnEdge\third_party\llama.cpp\common\speculative.cpp:1241-1680`.

### DFlash / DFlash2 — generic live DFlash hook, Dreamflash DFlash2 still simulation

BigMoe can load a separate DFlash draft model at `session.cpp:553-566`, create its context, and initialize the common speculative driver at `session.cpp:598-617`. The live driver is `common_speculative_impl_draft_dflash` in `third_party/llama.cpp/common/speculative.cpp:902-1233`: it reads `dflash.block_size`, extracts target-layer features, uses non-causal draft attention, injects target KV state, and verifies the predicted block.

The DFlash model implementation is `third_party/llama.cpp/src/models/dflash.cpp:6-46` and `:121-236`. It requires `target_layers` metadata in the draft GGUF. This is a generic DFlash integration; it is not proof that the official Dreamflash DFlash2 model and its trained taps are correctly wired for the exact target.

Dreamflash's DFlash2 path is instead `tools/speculative_decoding/dflash2_truth.py` and `docs/DFLASH2_PORT.md`. The truth model labels its acceptance profile as reference accounting, uses synthetic routing, and is not a live BMOE drafter. `docs/SPECULATION_TELEMETRY_GAP.md:62-89` records this boundary.

There is also a telemetry defect: `session.cpp:771-786` maps only MTP and n-gram to the resolved `RunInfo.spec`; DFlash is reported as `off`. Fixing source identity is required before comparing DFlash2 with MTP or n-gram.

### Pass-level expert deduplication — real demand dedup in BigMoe

The target verification batch reaches the router hook with multiple token rows. `RouterHook::flush_pending` in `core/src/moe/router_hook.cpp:1170-1200` charges a cache miss only once per expert in the batch. The comment explicitly describes the pass union: a missing expert is read once even when several verification tokens route it.

The actual read deduplication is in `core/src/moe/expert_stream_source.cpp:940-1083` for serial loading and `:1091-1308` for overlap loading. Both paths use `seen_` to make a unique per-layer expert set; the overlap path sorts it and emits projection-major jobs. This is the correct seam for a `K+1` verification union.

The limitation is telemetry, not the main dedup behavior. `stats()` at `expert_stream_source.cpp:1390-1435` currently sets `read_requests_submitted`, `read_requests_completed`, and `unique_extents_requested` all equal to `clookups_`, and reports all duplicate counters as zero. These fields are not an in-flight extent-dedup measurement. The cache-entry `seen_` behavior is real; the extent-level accounting contract is not.

### Async I/O, prefetch, overlap, and readiness — live host-side implementation

`ExpertStreamSource::io_worker` at `expert_stream_source.cpp:350-375` prioritizes real demand jobs, then drains queued speculative reads while the workers are idle. `prefetch` at `:378-484` commits cache pages and queues complete expert projections; `drain_spec` at `:486-521` performs the reads; `quiesce_spec` at `:523-622` either adopts route-ahead reads or cancels/integrates ordinary guesses.

Demand overlap is `load_layer_async` at `:1091-1308`. It publishes projection-major reads without waiting, and `on_expert_ready` at `:1310-1380` gates compute threads with a short x86 pause loop followed by a condition variable. `io_two_wave` publishes the first projection before committing the rest, reducing time to the first slice. The process-wide readiness hook is enabled only with the fork build (`BMOE_HAVE_EXPERT_READY_HOOK`).

Routing-side prefetch is in `core/src/moe/router_hook.cpp:716-1100` and `:1262-1540`:

- previous-token temporal prefetch (`prefetch_layers`),
- stale-gate predictive prefetch (`predict_prefetch`),
- lossy route-ahead (`route_ahead`),
- routing-ready early staging (`pre_stage`), and
- cache-aware expert dropping (`apply_drop`).

The configuration validation at `core/src/config.cpp:156-207` deliberately makes predictors mutually exclusive and excludes route-ahead from self-speculation. Dropping is explicitly lossy in `core/include/bmoe/config.h:106-123`; it must not be part of an exact 30/40 tok/s claim.

The current working tree contains uncommitted changes in the streaming source and router. They add invalid-ID guards, GPU top-k synchronization, host-buffer checks for dense weights, and a safer frequency-aware eviction scan. These changes are part of the inspected working tree, not a committed baseline.

### Host kernels — BigMoe uses llama.cpp; Dreamflash AVX2 is standalone

BigMoe's router gate mirror is primarily scalar F32/F16 accumulation in `core/src/moe/router_hook.cpp:515-581`; its quantized gate mirror is an aarch64-specific path at `:662-714`. The target Windows x86 path does not use a Dreamflash AVX2 expert executor.

Dreamflash's standalone kernels are `C:\Users\zacha\repos\Dreamflash\src\cpu_kernels.cpp:229-342` and `:424-496`:

- Q8_0 has direct AVX2/AVX512 dot kernels.
- IQ2_XXS, Q2_K, IQ3_XXS, and Q4_K_M are dequantized into a stack float buffer and then passed to a dense AVX2/AVX512 dot product.
- `parallel_rows` creates and joins `std::thread` objects on every call.
- The kernels are linked by Dreamflash's standalone CMake tests and benchmarks, not by BigMoe or llama.cpp.

This is not yet a fused IQ2_XXS/Q2_K production MoE GPU/CPU kernel. It is useful as a correctness fixture and a CPU baseline, but it should not be used as the target's 30/40 tok/s executor without a persistent worker pool and a full-expert benchmark.

## 3. What is only a Dreamflash prototype or model

### FreeToken/q* scheduler

`include/freetoken_plus_scheduler.h` and `src/freetoken_plus_scheduler.c:31-56` implement five route labels: GPU resident, GPU transferred, CPU host execution, SSD-to-GPU, and SSD-to-CPU. The scheduler performs a single-expert tier lookup and compares fixed transfer/kernel estimates. Defaults are 24 GB/s PCIe, 3.2 GB/s SSD, 7.3 MB/expert, 45 us GPU, and 120 us CPU.

`src/memory_manager.c` tracks tier residency and recency, but it does not own weight buffers, H2D events, or a thread-safe global cache. The scheduler is not called by BigMoe. `tools/freetoken_plus/adaptive_q_star.py` is the same policy in Python.

The port document is candid about the missing implementation: `docs/FREETOKEN_PORT_MAP.md:12-43` calls for persistent HIP slots, pinned staging, asynchronous H2D, real GPU quantized kernels, CPU fallback, and later q* integration. Its recommended implementation order is still a design plan.

### Dreamflash pipelined loader

`include/pipelined_loader.h` and `src/pipelined_loader.c:51-121` provide two aligned staging buffers but only one `expert_io_request_t req_inflight`. `prefetch_next` rejects a second in-flight request and `commit_current` waits for the request before inserting a metadata key. It does not perform H2D, GPU execution, or multi-request batching.

Dreamflash's I/O layer is real on Windows (`ReadFile`/`GetOverlappedResult` in `src/expert_io.c:155-216`) and synchronous on POSIX; io_uring is explicitly unimplemented (`src/expert_io.c:4-7`, `:289-290`). This is separate from BigMoe's already integrated Windows reader pool.

### Speculation simulator and adaptive router

`tools/speculative_decoding/draft_simulator.py:117-280` generates synthetic routes, injects an `expert_locality_overlap` parameter, and deduplicates `(layer,expert)` keys in the simulation. `cost_model.py:68-118` models pipelined transfer as `max(SSD, PCIe)` when enabled. `run_speculative.py` explicitly labels the access stream as synthetic and the output as assumed/modelled.

`tools/speculative_decoding/adaptive_router.py:12-100` has the desired proposer enum and a quarantine controller, but no connection to BigMoe's C++ session, router hook, or metrics sink. Its N-gram/MTP/DFlash2 thresholds are policy placeholders until measured on this target.

The Dreamflash CMake target (`CMakeLists.txt:7-25`) builds only the standalone C/CPU sources. The `rocm-discrete` Makefile target is an echo/template with its HIP command commented out (`Makefile:85-90`). `tools/benchmark_gpu_paths.hip` is a byte-touch transfer benchmark, not a production IQ2_XXS/Q2_K GEMV.

## 4. Routing-overlap analysis for the exact target

The exact target route artifact is `C:\Users\zacha\repos\Dreamflash\results\authoritative_target_run_route.csv`:

- 258 rows = 43 layer groups × 6 selected experts.
- Only phase 0, step 0 is present; there are no adjacent decode tokens.
- Every layer has six selected IDs in the 160-expert namespace.
- Route residency is 0% hit for the captured pass.

The paired I/O artifact has 729 aligned request rows, three projection classes, 1,826,095,104 requested bytes, and 1,829,081,088 physical read bytes. The small difference is Windows/direct-I/O alignment and request merging, not a reduction in logical routed payload.

There is therefore no target-specific temporal Jaccard value yet. The six-workload report in `docs/REAL_ROUTING_REPORT.md` is explicitly generated by a workload-conditioned Markov router, uses 256 experts, and states that it is not an observation of the DeepSeek-V4 router. Its Jaccard ranges are useful priors for experiment design only.

For an actual verification pass with `K` draft tokens, define `S[l,j]` as the six-expert set at layer `l` for candidate row `j`, where `j=0` is the anchor. The correct accounting is:

```text
raw accesses             = 43 × 6 × (K + 1)
unique pass keys         = Σ_l | union_j S[l,j] |
unique routed bytes      = unique pass keys × 7,077,888
dedup fraction           = 1 - unique pass keys / raw accesses
bytes per accepted token = unique routed bytes / committed tokens in the pass
```

For two size-six sets with measured Jaccard `J`, the expected new experts in the second set are `6(1-J)/(1+J)`. That relationship is useful for a first-order budget, but the implementation must use the exact union because multi-token unions and layer distributions are not determined by pairwise Jaccard.

As a mathematical null model, independently random top-6 sets from 160 experts share 0.225 experts on average and have Jaccard about 0.019. Any materially larger measured value is useful locality; it must be measured from real target logits, not copied from the synthetic 256-expert report.

## 5. Concrete path to 30 and 40 tok/s

### Gate A — raw GPU baseline before speculation

Run GPU-1/GPU-2/GPU-3 against the exact D: GGUF with greedy top-6, all 43 layers, no `--drop-cold-experts`, no `--n-expert-used`, no speculative flags, and no shortened context. The gates need to establish:

1. CPU-reference versus GPU production-kernel logits/route parity over a deterministic fixture.
2. Resident expert kernel time, pinned-RAM-to-GPU time, SSD-to-host time, H2D time, launch time, router-transfer time, and p99 values.
3. End-to-end target-only throughput with accepted-token timestamps, not warm-up, proposed tokens, or byte-touch throughput.
4. No unspecified launch failures, OOM, swap, thermal throttling, or silent expert drops.

The current exact-model artifacts do not pass this gate: `authoritative_target_decode.json` records 0.018 tok/s and 55.111 s/token for a target-only CPU-expert run, while `authoritative_gpu_probe.json` records zero emitted tokens and a ROCm unspecified launch failure. `gpu-1.metrics.csv`, `gpu-2.metrics.csv`, and `gpu-test4.metrics.csv` do not contain completed metric rows.

### Gate B — production GPU expert path

The target's full routed cold payload cannot be transferred to the GPU for every token at the target rates. At the measured large-transfer pinned-H2D rate of about 25.77 GB/s, 1.826 GB requires about 70.9 ms before kernel work. The storage ceiling is tighter: at 3.15 GB/s, 30 tok/s allows at most 0.105 GB of SSD traffic per accepted token and 40 tok/s allows at most 0.0788 GB before all compute and synchronization.

The production path therefore needs:

- a persistent GPU expert-slot cache keyed by `(layer,expert)`;
- a pinned host bank and bounded SSD-to-host staging ring;
- one batched H2D submission per projection/pass rather than one copy/launch per expert;
- a fused or grouped IQ2_XXS gate/up and Q2_K down GPU kernel;
- a compute stream plus copy stream synchronized by events;
- generation-protected cache entries so current-layer and in-flight entries cannot be evicted; and
- a fixed-shape HIP graph or preallocated command path after the route shape is known.

The 12 GiB device must reserve dense weights, KV, scratch, and allocator slack first. The remaining expert-cache budget must be measured, not assumed. A useful first sweep is several bounded budgets after dense allocation, with cache pressure and p99 stalls recorded for each.

### 30 tok/s implementation target

The 30 tok/s path should be built in this order:

1. Pass GPU-1/GPU-2/GPU-3 with exact production arithmetic.
2. Add the persistent GPU/host tier cache and real per-tier telemetry.
3. Reuse BigMoe's existing per-layer pass union (`seen_` and `flush_pending`) for `K+1` verification rows, but extend it to a real in-flight extent map and H2D copy deduplication.
4. Add SSD-to-pinned-host-to-GPU overlap using the existing BigMoe worker pool as the read side and a new HIP copy stream as the transfer side. Keep demand jobs ahead of guesses.
5. Tune current-layer pinning, two-wave projection publication, and cache eviction. The hard safety rule is no eviction of current-generation or in-flight entries.
6. Enable MTP only when its measured accepted-prefix yield beats the target-only baseline after draft, catch-up, verification, and extra routed bytes are included. Start with `K=2`, then `K=3/4`.
7. Enable n-gram as the zero-read fast path for long suffix matches; abstention must fall through to the exact target-only path without paying speculative setup.

At 30 tok/s the total accepted-token budget is 33.33 ms. A practical storage budget is no more than roughly half the measured SSD bandwidth, about 0.052 GB per accepted token, leaving room for compute, queueing, and p99 variance. This corresponds to roughly seven 7.08 MB expert misses per accepted token and must be checked against the measured route union, not used as a claim.

### 40 tok/s implementation target

The 40 tok/s stretch goal needs the same raw-GPU/cache/pipeline foundation plus an adaptive proposer. It is unlikely to be reached by a cold full-payload transfer strategy.

1. Use n-gram first for high-repetition code, JSON, and templated output.
2. Use MTP for high-confidence short blocks, capped at the largest `K` whose measured `accepted_tokens / verify_pass_ms` beats AR.
3. Validate the exact DFlash2 draft GGUF, target taps, block width, and acceptance distribution inside the live BMOE session. Do not substitute the Qwen reference acceptance table from `dflash2_truth.py`.
4. Make proposer selection utility-based: `committed_tokens / (draft + verify + critical-path I/O + management)`. Include unique pass bytes and cache tier in the utility.
5. Add hysteresis and immediate fallback to AR when the rolling utility drops below the target-only baseline, the H2D/SSD queue is saturated, or p99 stalls exceed the budget. Quarantine is a safety mechanism, not evidence of performance.

For a raw target-only baseline `B` and a speculative pass wall time `T_pass`, the required expected committed tokens per pass for target `T` is:

```text
required committed tokens/pass >= T × T_pass / 1000
```

when `T_pass` is measured in milliseconds. This formula should drive K selection from live data; a fixed “K=3..4” recommendation is not sufficient.

### 99% stability definition

Use non-overlapping one-second windows of committed user-visible tokens. Require `P(window >= 30) >= 0.99` and `P(window >= 40) >= 0.99` separately, with at least 512 committed tokens, three distinct prompts/workloads, five runs, no swap/OOM, and no thermal throttling. Record p01/p05, worst window, SSD/H2D rates, cache tier hits, speculative acceptance, rejection, and prefetch waste.

The existing `docs/VERIFIED_STABILITY_REPORT.md` is synthetic replay evidence; its pooled `P(>=40)=0.7675` is not a hardware result. `docs/SPECULATION_TELEMETRY_GAP.md` explains why the current grouped progress rows cannot authenticate speculative per-token windows: only the first committed token in a group receives nonzero wall time.

## 6. Instrumentation required before optimization claims

Add two records per run:

### Committed-token event

Include `run_id`, `pass_id`, `step`, monotonic emission timestamp, token ID/piece, source, token role (`target_anchor`, `accepted_draft`, `fallback_target`), and `committed=true`.

### Speculation-pass event

Include source/model identity, start position, configured K, drafted/verified/accepted/rejected counts, committed count, matched positions, draft/verify/total times, target KV keep, and the rollback position.

Add a pass dedup ledger with raw accesses, unique `(layer,expert)` transfers, avoided transfers, raw/unique bytes, and the exact key set or a reproducible trace reference. Add separate counters for requested extents, unique extents, duplicate suppression, aligned bytes, prefetch bytes, useful prefetch bytes, wasted prefetch bytes, and stale/cancelled bytes.

This closes the current gap in `IExpertSource::Stats` and makes physical bus measurements reconcile with logical route unions.

## 7. Priority order

| Priority | Change | Why |
|---:|---|---|
| P0 | Verify GPU-1/GPU-2/GPU-3 with production IQ2_XXS/Q2_K arithmetic | Establishes a real ceiling and catches ROCm failures before speculation work |
| P0 | Add committed-token and pass-level telemetry | Makes 30/40 and dedup claims auditable |
| P1 | Persistent GPU slot cache + pinned host ring + event-based H2D | Removes the impossible full-cold-payload-per-token bottleneck |
| P1 | Batched pass-union staging and in-flight extent dedup | Converts K+1 verification from K+1 reads into one exact union |
| P1 | Fused/grouped target-format GPU kernels | Makes GPU execution competitive with copy and launch overhead |
| P1 | SSD/read, H2D, and compute overlap with bounded queues | Hides storage and transfer latency without delaying demand |
| P2 | Calibrated q* planner over measured route costs | Chooses CPU/GPU per missing group instead of fixed estimates |
| P2 | N-gram and MTP adaptive policies | Low-risk gain first, then measured self-speculation |
| P2 | Live DFlash2 integration and source telemetry | Required for the 40 tok/s stretch path if MTP is insufficient |
| P3 | HIP graph replay and deeper predictor prefetch | Apply only after queues, shapes, and cache behavior are stable |

## 8. Audited artifacts and repository state

Primary exact-model artifacts:

- `C:\Users\zacha\repos\Dreamflash\results\authoritative_target_run.json` — exact model, target-only bounded run, no first token.
- `C:\Users\zacha\repos\Dreamflash\results\authoritative_target_decode.json` — one-token exact-model CPU-expert probe at 0.018 tok/s.
- `C:\Users\zacha\repos\Dreamflash\results\authoritative_target_run_route.csv` — one phase/step, 258 routed rows.
- `C:\Users\zacha\repos\Dreamflash\results\authoritative_target_run_io.csv` — 1.826095104 GB logical request bytes and aligned reads.
- `C:\Users\zacha\repos\Dreamflash\results\authoritative_gpu_probe.json` — GPU offload probe failed before first token.
- `C:\Users\zacha\repos\Dreamflash\docs\QSTAR_VALIDATION.md` — measured transfer boundary and standalone CPU fixture; explicitly not production GPU GEMV.
- `C:\Users\zacha\repos\Dreamflash\docs\SPECULATION_TELEMETRY_GAP.md` — current evidence and telemetry limitations.

The inspected BigMoe working tree was dirty before this audit in `core/include/bmoe/expert_source.h`, `core/src/moe/dense_weights.cpp`, `core/src/moe/expert_stream_source.cpp`, `core/src/moe/expert_stream_source.h`, `core/src/moe/router_hook.cpp`, `core/src/moe/router_hook.h`, plus untracked `docs/plans/`. Dreamflash had untracked result artifacts. No source code was changed by this audit.
