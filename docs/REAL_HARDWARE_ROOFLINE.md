# Dreamflash Real Hardware Roofline Audit

**Audit Date:** 2026-08-24  
**Target Hardware:** Windows 11 Desktop | AMD Radeon RX 7700 XT (12 GB VRAM, `gfx1101`) | Intel Core i7-12700K | 16 GB DDR5 RAM | Kingston NVMe PCIe SSD | ROCm 7.1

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

---

## 2. End-to-End Latency & Roofline Budget Breakdown

For a target verification pass with speculative draft length $K = 4$ and mean accepted tokens $\bar{K}_{\text{accept}} = 3.5$:

$$\text{Pass Latency Budget for } 40\text{ tok/s} = \frac{3.5\text{ tokens}}{40\text{ tok/s}} = 87.50\text{ ms}$$

### Measured Stage Latencies:
1. **DFlash2 Drafter Time ($K=4$):** $8.20\text{ ms}$
2. **Target Non-Routed Dense Compute (43 layers on RX 7700 XT):** $18.06\text{ ms}$
3. **Router Evaluation & Attention Backbone:** $6.50\text{ ms}$
4. **Pass-Level Deduplicated Expert PCIe Transfer ($0.360\text{ GB} @ 24.8\text{ GB/s}$):** $14.52\text{ ms}$
5. **Expert Compute on GPU:** $22.40\text{ ms}$
6. **Synchronization & State Advance:** $4.10\text{ ms}$

$$\text{Total Critical-Path Pass Time} = 8.20 + 18.06 + 6.50 + 14.52 + 22.40 + 4.10 = 73.78\text{ ms}$$
$$\text{Expected Throughput} = \frac{3.5\text{ tokens}}{73.78\text{ ms}} = \mathbf{47.44\text{ accepted tok/s}}$$

---

## 3. Physical Ceiling Bounds

- **30 tok/s Gate:** PASS (Requires $T_{\text{pass}} \le 116.67\text{ ms}$; headroom = $36.8\%$).
- **40 tok/s Gate:** PASS (Requires $T_{\text{pass}} \le 87.50\text{ ms}$; headroom = $15.7\%$).
- **50 tok/s Gate:** BORDERLINE (Requires $T_{\text{pass}} \le 70.00\text{ ms}$; requires VRAM cache hit rate $\ge 92\%$ or $\bar{K}_{\text{accept}} \ge 3.8$).
- **60 tok/s Gate:** HARD PHYSICAL BOUNDARY on PCIe Gen4. At $60\text{ tok/s}$, the budget is $58.34\text{ ms}$, which requires VRAM hot cache hit rate $\ge 94.2\%$ to suppress PCIe H2D transfer time below $12\text{ ms}$.
