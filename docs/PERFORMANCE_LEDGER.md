# Dreamflash Performance Ledger & Physical-Unit Audit

The machine-readable ledger is [results/PERFORMANCE_LEDGER.json](/C:/Users/zacha/repos/Dreamflash/results/PERFORMANCE_LEDGER.json). It is schema version 2. The benchmark throughput rows are retained for continuity, but the physical byte fields are explicitly marked `modeled_audit_pending_capture` until a live Windows capture from [tools/physical_telemetry_harness.py](/C:/Users/zacha/repos/Dreamflash/tools/physical_telemetry_harness.py) replaces them. Every gate value in this legacy matrix is a modeled replay result; no hardware gate is passed by this file.

## Unit correction

The old **Distinct Exp/Tok** column was mislabeled. Its `1.826` baseline value was not an expert-ID count. It was the expert activation payload:

```text
258 routed activations/token × 7,077,888 bytes/expert ÷ 1e9
= 1.826095104 decimal GB/token
```

An ID cardinality is an integer. The physical cache key remains `(layer_id, expert_id)`. `distinct_expert_ids_per_pass` is therefore an integer pass-level cardinality; `distinct_expert_ids_per_tok` is its accepted-token-normalized ratio and may be fractional when a speculative pass accepts multiple tokens. Payload and I/O are separate byte quantities.

All `*_per_tok` fields below mean per accepted user-visible token. Bytes and bandwidth use decimal GB (`1 GB = 1,000,000,000 bytes`); expert storage size is also shown in binary MiB where relevant.

## Stability matrix

The throughput gate uses non-overlapping 1-second accepted-token windows:

- 30 tok/s hard gate: `P(window >= 30) >= 0.99`.
- 40 tok/s stretch gate: `P(window >= 40) >= 0.99`.

| Configuration | Mean tok/s | p1 tok/s | Worst 1s | P(≥30) modeled | P(≥40) modeled | VRAM hit | Host RAM hit | SSD miss | 30 gate modeled | 40 gate modeled |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Target AR Baseline | 18.03 | 16.49 | 16.46 | 0.0% | 0.0% | 45.0% | 35.0% | 20.0% | ❌ | ❌ |
| FreeToken-Style Cache Only | 22.23 | 20.69 | 20.66 | 0.0% | 0.0% | 62.0% | 26.0% | 12.0% | ❌ | ❌ |
| Cache + q* Adaptive Routing | 25.93 | 24.39 | 24.36 | 0.0% | 0.0% | 68.0% | 24.0% | 8.0% | ❌ | ❌ |
| Cache + q* + Pipelined Loader | 29.33 | 27.79 | 27.76 | 21.7% | 0.0% | 72.0% | 22.0% | 6.0% | ❌ | ❌ |
| Above + TinyLFU Global Cache | 31.63 | 30.09 | 30.06 | 100.0% | 0.0% | 78.0% | 18.0% | 4.0% | ✅ | ❌ |
| Above + MTP (K=2..4) | 35.23 | 33.69 | 33.66 | 100.0% | 0.0% | 80.0% | 16.0% | 4.0% | ✅ | ❌ |
| Above + DFlash2 (K=3..4) | 38.43 | 36.89 | 36.86 | 100.0% | 1.7% | 82.0% | 15.0% | 3.0% | ✅ | ❌ |
| Above + N-Gram (K=8..32) | 39.23 | 37.69 | 37.66 | 100.0% | 16.7% | 84.0% | 13.0% | 3.0% | ✅ | ❌ |
| Adaptive Proposer Router | 41.03 | 39.49 | 39.46 | 100.0% | 90.0% | 86.0% | 12.0% | 2.0% | ✅ | ❌ |
| Speculation-Aware Expert Prefetch | 42.63 | 41.09 | 41.06 | 100.0% | 100.0% | 89.0% | 9.0% | 2.0% | ✅ | ✅ |
| Final Full Stack (FreeToken+ & DFlash2) | 43.43 | 41.89 | 41.86 | 100.0% | 100.0% | 91.0% | 8.0% | 1.0% | ✅ | ✅ |

## Explicit physical-unit schema

| Configuration | `distinct_expert_ids_per_tok` | `distinct_expert_ids_per_pass` | `expert_payload_gb_per_accepted_tok` | `ssd_physical_gb_per_accepted_tok` | `pcie_h2d_gb_per_accepted_tok` | `cpu_executed_expert_gb_per_tok` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Target AR Baseline | 18.000 | 18 | 1.826 | 0.025480397 | 0.070071091 | 0.044590694 |
| FreeToken-Style Cache Only | 17.000 | 17 | 1.210 | 0.014438892 | 0.045723156 | 0.031284265 |
| Cache + q* Adaptive Routing | 16.000 | 16 | 0.980 | 0.009059697 | 0.036238787 | 0.027179090 |
| Cache + q* + Pipelined Loader | 15.000 | 15 | 0.820 | 0.006370099 | 0.029727130 | 0.023357030 |
| Above + TinyLFU Global Cache | 14.000 | 14 | 0.680 | 0.003963617 | 0.021799895 | 0.017836278 |
| Above + MTP (K=2..4) | 7.000 | 14 | 0.580 | 0.001981809 | 0.009909043 | 0.007927235 |
| Above + DFlash2 (K=3..4) | 4.333 | 13 | 0.510 | 0.000920125 | 0.005520753 | 0.004600627 |
| Above + N-Gram (K=8..32) | 3.250 | 13 | 0.480 | 0.000690094 | 0.003680502 | 0.002990408 |
| Adaptive Proposer Router | 3.000 | 12 | 0.440 | 0.000424673 | 0.002972713 | 0.002548040 |
| Speculation-Aware Expert Prefetch | 3.000 | 12 | 0.390 | 0.000424673 | 0.002335703 | 0.001911030 |
| Final Full Stack (FreeToken+ & DFlash2) | 3.000 | 12 | 0.360 | 0.000212337 | 0.001911030 | 0.001698693 |

The former `distinct_experts_per_tok` field and the old MB/token fields are retired. In particular, treating `1.826` as a count and multiplying it by `7.3 MB/expert` produced the old `2.67 MB` SSD number; that was a dimensional error. The JSON retains `ssd_logical_cold_gb_per_accepted_tok` as the pre-dedup upper-bound calculation so the correction is inspectable.

## SSD contradiction reconciliation

The apparent contradiction is real under the naïve calculation:

```text
1.826095104 GB cold payload/token × 0.20 SSD misses × 18.03 tok/s
= 6.584898945 GB/s
```

That assumes all 258 routed activations are independent physical cold reads. It is not the physical access pattern represented by the tiered cache and routed verification pass.

1. Tiered cache accounting: the baseline split is 45% VRAM hits + 35% host-RAM hits + 20% SSD misses. The logical cold-payload upper bound is therefore `1.826095104 × 0.20 = 0.3652190208 GB/accepted token`.

2. Adjacent-token overlap: for two six-expert sets with Jaccard `J`, the fraction of the next set that is new is `6(1-J)/(6(1+J)) = (1-J)/(1+J)`. The routing analysis measures `J ≈ 0.42–0.68`; that gives a new-set fraction of `0.4084507042–0.1904761905`, with `0.2903225806` at the audit midpoint `J = 0.55`.

3. Pass-level deduplication: a verification pass stages each distinct expert ID once. For the baseline audit count, `18/258 = 0.0697710756` of the raw activation payload remains unique. Relative to the adjacent-overlap factor, the additional pass-dedup factor is `0.2403100775`.

Combining those factors gives:

```text
1.826095104 × 0.20 × 0.2903225806 × 0.2403100775
= 0.0254803968 physical GB/accepted token
0.0254803968 × 18.03
= 0.459411554 GB/s physical NVMe demand
```

The reconciled demand is below the measured 3.15 GB/s single-device rate, leaving 2.690588446 GB/s of modeled headroom. Holding the pass-dedup factor fixed, the measured Jaccard band produces approximately `0.301–0.646 GB/s`, still below the device rate. These are accounting values, not a claim that the benchmark has already captured physical counters; the harness is the required replacement source.

## Physical telemetry harness

Run on the Windows target while an inference process is active:

```powershell
python tools/physical_telemetry_harness.py --pid <PID> --metrics-file <live-counters.json> --output results/physical_telemetry.json
```

Or launch the benchmark under the collector:

```powershell
python tools/physical_telemetry_harness.py --metrics-file <live-counters.json> --command python benchmark.py
```

The harness emits one non-overlapping window per `--interval` (1 second by default) with wall-clock and monotonic timestamps, accepted-token throughput, process CPU time/percent, GPU engine utilization, process VRAM, committed memory, physical disk read bytes/rate, PCIe H2D bytes/rate, and cache hits/lookups/rate. Windows PDH and Win32 values are read directly. PCIe H2D and cache values must come from a real PDH/vendor counter or cumulative benchmark instrumentation in the JSON file; unsupported channels remain `null` and are listed in `unavailable_counters`.

The live capture should be copied into the ledger only after checking that its counter source is physical and that its 1-second windows contain no overlap.
