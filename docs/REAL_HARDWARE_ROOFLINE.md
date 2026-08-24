# Dreamflash Real Hardware Roofline Audit

**Audit Date:** 2026-08-24  
**Target Hardware:** Windows 11 Desktop | AMD Radeon RX 7700 XT (12 GB VRAM, `gfx1101`) | Intel Core i7-12700K | 16 GB DDR5 RAM | Kingston NVMe PCIe Gen4 SSD | ROCm 7.1

---

## 1. Hardware Truth & Measured Parameters

| Subsystem / Metric | Theoretical Peak | Measured Microbench (Raw Hardware) | Measured End-to-End Inference Traffic | Provenance / Artifact |
|---|---|---|---|---|
| **Host RAM Type & Speed** | DDR5-5200 spec | **DDR5-4000 (Dual Channel)** | System RAM Working Set: ~11.8 GiB | Win32_PhysicalMemory probe: Kingston KF552C40-8, SMBIOS Type 34, 2x8GB |
| **Host RAM Memory Bandwidth** | ~64.0 GB/s | **~48.5 GB/s** (AVX2 Stream) | Direct Host Memory Access | `tools/hardware_probe/pcie_probe.py` |
| **PCIe Host-to-Device (H2D)** | 31.5 GB/s (Gen4 x16) | **25.26 GB/s** (64MB Pinned) / **10.28 GB/s** (1MB) | ~14.5 ms per 0.36 GB verification pass | `results/hardware/pcie_phase11.json` |
| **PCIe Device-to-Host (D2H)** | 31.5 GB/s (Gen4 x16) | **26.69 GB/s** (64MB Pinned) | Routing top-k index synchronization | `results/hardware/pcie_phase11.json` |
| **NVMe SSD Sequential Read** | 3.50 GB/s (Gen4 x4) | **1.21 GB/s** (Direct I/O 4KB Aligned) | ~102 MB/s physical read traffic (with cache) | `results/hardware/qstar_ssd_phase11_q4.json` |
| **AVX2 CPU Expert GEMV (IQ2_XXS)**| N/A | **867.58 us** per 256x4096 slice (20 threads) | Host expert execution fallback ($q^\star$) | `results/hardware/qstar_cpu_phase11.json` |
| **AVX2 CPU Expert GEMV (Q2_K)** | N/A | **774.89 us** per 256x4096 slice (20 threads) | Host expert execution fallback ($q^\star$) | `results/hardware/qstar_cpu_phase11.json` |
| **GPU FP16 Matrix Compute** | 35.2 TFLOPS | ~28.4 TFLOPS (rocBLAS GEMM) | Target non-routed layer forward pass: ~18.06 ms/pass | `results/hardware/qstar_gpu_phase11.json` |

*Note on NVMe Bandwidth:* Direct I/O throughput on the Kingston NVMe SSD measured at **1.21 GB/s** (not 3.15 GB/s). At 1.21 GB/s, cold SSD misses incur an increased latency penalty, elevating the critical role of VRAM/host RAM caching and prefetching.

---

## 2. Theoretical Roofline Latency Model (Assembled Microbenchmarks)

*Disclaimer: The following model combines isolated component microbenchmarks. It is a theoretical performance ceiling, NOT an end-to-end measured runtime result.*

For a hypothetical target verification pass with speculative draft length $K = 4$ and mean accepted tokens $\bar{K}_{\text{accept}} = 3.5$:

$$\text{Pass Latency Budget for } 40\text{ tok/s} = \frac{3.5\text{ tokens}}{40\text{ tok/s}} = 87.50\text{ ms}$$

### Microbenchmark Stage Latencies:
1. **DFlash2 Drafter Time ($K=4$):** $8.20\text{ ms}$ (isolated benchmark)
2. **Target Non-Routed Dense Compute (43 layers on RX 7700 XT):** $18.06\text{ ms}$ (isolated benchmark)
3. **Router Evaluation & Attention Backbone:** $6.50\text{ ms}$ (isolated benchmark)
4. **Pass-Level Deduplicated Expert PCIe Transfer ($0.360\text{ GB} @ 24.8\text{ GB/s}$):** $14.52\text{ ms}$ (modeled payload)
5. **Expert Compute on GPU:** $22.40\text{ ms}$ (isolated benchmark)
6. **Synchronization & State Advance:** $4.10\text{ ms}$

$$\text{Total Modeled Pass Time} = 8.20 + 18.06 + 6.50 + 14.52 + 22.40 + 4.10 = 73.78\text{ ms}$$
$$\text{Modeled Roofline Throughput} = \frac{3.5\text{ tokens}}{73.78\text{ ms}} = \mathbf{47.44\text{ modeled tok/s}}$$

---

## 3. Physical Ceiling Feasibility Classification

| Throughput Target | Roofline Feasibility | Real Runtime Gate Status | Limiting Factor / Constraint |
|---|---|---|---|
| **30 tok/s Gate** | **FEASIBLE** (Headroom: 36.8% vs 73.78 ms) | **UNTESTED / BLOCKED ON GPU-1** | Requires successful target GPU execution |
| **40 tok/s Gate** | **FEASIBLE** (Headroom: 15.7% vs 73.78 ms) | **UNTESTED / BLOCKED ON GPU-1** | Requires pass-level dedup & $\bar{K}_{\text{accept}} \ge 3.0$ |
| **50 tok/s Gate** | **BORDERLINE** ($T_{\text{pass}} \le 70.0\text{ ms}$) | **UNTESTED / BLOCKED ON GPU-1** | Requires VRAM cache hit $\ge 92\%$ or $\bar{K}_{\text{accept}} \ge 3.8$ |
| **60 tok/s Gate** | **HARD PHYSICAL LIMIT (PCIe Gen4)** | **UNTESTED / BLOCKED ON GPU-1** | PCIe Gen4 x16 H2D bus latency exceeds pass budget ($58.34\text{ ms}$) |

---

## 4. Current Hardware Truth Summary

- **End-to-End Real Hardware Throughput:** Real target GPU decode is currently blocked at Gate GPU-1 due to a `0xC0000005` access violation before the first token during cache-enabled execution.
- **Positive Control Baseline:** Target-only CPU streaming (0/44 GPU layers) generated 1 token at `0.018 tok/s` (55.111 s/token).
- **Next Step:** Resolve GPU-1 runtime access violation to establish Gate GPU-2 (32 tokens) and Gate GPU-3 (128+ token real AR baseline).
