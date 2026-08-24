# Verified Stability and Physical Ceiling Report

Generated: `2026-08-24T11:46:59.433999+00:00`
Evidence mode: **replay** (`synthetic_replay`)

> This report distinguishes deterministic replay from externally supplied token events. A replay gate result is an evaluated model outcome, not a hardware throughput claim.

## Phase 6–10: window protocol

- Windows: **3,600** non-overlapping one-second intervals.
- Interval rule: half-open `[n, n+1)`; adjacent windows share a boundary but no time.
- Workloads: **8**, with equal blocks of 450 windows.
- Gate rule: `P(window >= threshold) >= 0.99`; minimum passing windows for this run: `3564`.

## Throughput results

| Workload | Windows | Mean tok/s | p01 tok/s | P≥30 | P≥40 | P≥50 | P≥60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal conversational chat | 450 | 43.38 | 41.00 | 1.0000 (450/450) | 1.0000 (450/450) | 0.0000 (0/450) | 0.0000 (0/450) |
| Novel literary prose | 450 | 42.58 | 40.00 | 1.0000 (450/450) | 0.9956 (448/450) | 0.0000 (0/450) | 0.0000 (0/450) |
| Python / C++ code generation | 450 | 41.87 | 40.00 | 1.0000 (450/450) | 0.9933 (447/450) | 0.0000 (0/450) | 0.0000 (0/450) |
| Step-by-step math reasoning | 450 | 42.16 | 40.00 | 1.0000 (450/450) | 0.9978 (449/450) | 0.0000 (0/450) | 0.0000 (0/450) |
| JSON / structured schema output | 450 | 43.92 | 42.00 | 1.0000 (450/450) | 1.0000 (450/450) | 0.0000 (0/450) | 0.0000 (0/450) |
| Tool-call / agent command execution | 450 | 41.49 | 38.49 | 1.0000 (450/450) | 0.9511 (428/450) | 0.0000 (0/450) | 0.0000 (0/450) |
| Long-context continuation | 450 | 38.41 | 36.00 | 1.0000 (450/450) | 0.1911 (86/450) | 0.0000 (0/450) | 0.0000 (0/450) |
| High-entropy random topic text | 450 | 36.79 | 34.00 | 1.0000 (450/450) | 0.0111 (5/450) | 0.0000 (0/450) | 0.0000 (0/450) |
| **Pooled** | **3600** | **41.32** | **35.00** | **1.0000 (3600/3600)** | **0.7675 (2763/3600)** | **0.0000 (0/3600)** | **0.0000 (0/3600)** |

The 50 and 60 tok/s rows are exploration thresholds; they are reported with the same denominator but are not additional acceptance gates.

## Phase 13–16: speculation and deduplication

### DFlash2

| K | Mean accepted draft tokens | Mean unique experts | Expert ratio | Extra SSD experts |
|---:|---:|---:|---:|---:|
| 2 | 1.606 | 359.71 | 1.3942 | 101.72 |
| 3 | 2.332 | 409.53 | 1.5873 | 151.53 |
| 4 | 2.770 | 459.60 | 1.7814 | 201.60 |
| 5 | 3.280 | 510.16 | 1.9774 | 252.16 |
| 6 | 3.520 | 559.79 | 2.1697 | 301.79 |
| 8 | 4.440 | 657.96 | 2.5502 | 399.96 |

DFlash2 coverage is exactly K=2, 3, 4, 5, 6, and 8. The block-support flags from the existing truth model remain visible in the JSON artifact.

### Isolated proposer contributions

| Proposer | K | Baseline AR tok/s | Raw candidate tok/s | Deduplicated candidate tok/s | Dedup gain vs raw |
|---|---:|---:|---:|---:|---:|
| MTP isolated | 2 | 2.51 | 2.08 | 4.64 | 55.23% |
| N-Gram isolated | 8 | 2.51 | 1.74 | 9.22 | 81.17% |

The transfer ledger charges one transfer per unique `(layer, expert)` key and records the avoided bytes. This is a proof of the accounting invariant and modelled transfer avoidance; it is not a substitute for a hardware bus trace.

## Phase 21–22: roofline at 50 / 60 / 75 tok/s

Selected SSD measurement: **0.135329 GB/s** random-cold 8 MiB reads; warm comparison: `0.269407 GB/s`.

| Target tok/s | Required SSD hit rate | Required VRAM hit rate for PCIe | Zero-cache SSD ceiling | Full-VRAM ceiling* |
|---:|---:|---:|---:|---:|
| 50 | 99.8518% | 73.71% | 0.0741 | 53.51 |
| 60 | 99.8765% | 78.10% | 0.0741 | 53.51 |
| 75 | 99.9012% | 82.48% | 0.0741 | 53.51 |

* Full-VRAM ceiling assumes 500 GB/s device bandwidth and 5 us per layer launch; those two values are not present in the hardware probe and are explicitly assumptions. The SSD and PCIe rows are bandwidth ceilings, so compute, synchronization, and cache misses can only make real throughput lower.

## Evidence limits

- The C: repository GGUF copy is incomplete and rejected by the loader; the complete
  exact-size D: copy loads successfully. The one-token D: probe measured 0.018 tok/s
  with 55.111 s/token, so it is execution evidence only and not a stability gate.
- Replay windows are deterministic workload-conditioned model output, not live token timings.
- External event mode validates token timestamps but cannot independently authenticate the producer.
- The pass-level transfer ledger proves modelled unique-key accounting; a PCIe/NVMe bus trace is still required for physical device proof.
- The SSD random-cold bandwidth is measured; PCIe and VRAM bandwidth values in the roofline are explicit assumptions.
- The Windows physical sampler captured loader-stage process/disk/VRAM counters for the
  exact model, but its bounded window ended before the successful token completed. GPU
  utilization, PCIe H2D, and cache counters remain unavailable.

## Reproduction

```text
python tools/verify_40tps.py
```

Result artifact: `results/VERIFIED_BENCHMARK_RESULTS.json`; report artifact: `docs/VERIFIED_STABILITY_REPORT.md`.
