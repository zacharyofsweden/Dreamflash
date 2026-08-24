# q★ Dynamic Scheduling Validation

Phase 11 was measured on 2026-08-24 on the target Windows machine:

| component | observed value |
|---|---|
| CPU | Intel Core i7-12700K, 12 cores / 20 logical processors |
| GPU | AMD Radeon RX 7700 XT, ROCm 7.1, gfx1101 |
| storage | Kingston NVMe SNVS500G on `C:` |
| CPU fixture | 256 × 4096 quantized matrix, AVX2, 20 worker threads |
| representative route fixture | Q4_K_M, 589,824 bytes |

The raw measurements are in [`results/hardware/qstar_routes_phase11.json`](../results/hardware/qstar_routes_phase11.json), [`results/hardware/qstar_cpu_phase11.json`](../results/hardware/qstar_cpu_phase11.json), [`results/hardware/qstar_gpu_phase11.json`](../results/hardware/qstar_gpu_phase11.json), and [`results/hardware/pcie_phase11_pageable.json`](../results/hardware/pcie_phase11_pageable.json).

## Five execution routes

The Q4_K_M route matrix below is measured latency in microseconds. CPU-only rows are the mean of 100 timed calls; HIP rows include p50/p95/p99 samples from 200 calls.

| route | mean | p50 | p95 | p99 | measurement |
|---|---:|---:|---:|---:|---|
| GPU resident | 33.19 | 32.0 | 35.2 | 59.5 | device-resident byte-touch kernel |
| RAM → GPU + launch | 102.28 | 94.3 | 134.8 | 246.3 | pinned H2D copy, then the same kernel |
| RAM → CPU via AVX2 | 798.86 | — | — | — | `benchmark_cpu_kernels.exe`, no I/O |
| SSD → RAM → GPU | 796.73 | 784.2 | 874.7 | 1,012.9 | direct `ReadFile`, H2D copy, then kernel |
| SSD → RAM → CPU | 1,356.50 | — | — | — | direct `ReadFile`, then AVX2 GEMV |

The GPU executable uses a deliberately small HIP byte-touch kernel because this repository does not contain a production HIP quantized GEMV implementation. These two GPU rows therefore validate the transfer/launch boundary used by q★, not the final GPU quantized arithmetic. The CPU rows execute the repository’s real AVX2 quantized kernels.

The measured ordering for this representative matrix is:

```text
GPU resident < RAM → GPU < SSD → RAM → GPU ≈ RAM → CPU < SSD → RAM → CPU
```

The cold GPU route is only about 2.8 µs faster than the cold CPU route in this run. That is a scheduling boundary result, not evidence that a full production GPU expert kernel has this latency.

## All CPU quantization formats

| quantization | weight bytes | AVX2 GEMV mean (µs) | GPU resident touch mean (µs) | H2D + launch mean (µs) |
|---|---:|---:|---:|---:|
| IQ2_XXS | 270,336 | 867.58 | 38.89 | 110.68 |
| Q2_K | 344,064 | 774.89 | 33.73 | 93.14 |
| IQ3_XXS | 401,408 | 820.79 | 32.49 | 97.29 |
| Q4_K_M | 589,824 | 848.42 | 35.40 | 103.89 |
| Q8_0 | 1,114,112 | 1,858.64 | 35.88 | 124.71 |

The CPU benchmark output checksum was stable for all five formats (`4096`, `1024`, `4096`, `4096`, `4096`). The HIP checksum only confirms that the GPU touch kernel consumed the supplied bytes; it is not a CPU/GPU numerical-equivalence test.

## PCIe H2D evidence

The corrected probe loads the target’s versioned `amdhip64_7.dll` and uses HIP pinned host allocation with the required three-argument `hipHostMalloc` ABI. It reports real DMA, not a bandwidth model.

| buffer | pinned H2D | pageable H2D |
|---:|---:|---:|
| 1 MiB | 9.57 GB/s | 5.59 GB/s |
| 4 MiB | 19.41 GB/s | 8.54 GB/s |
| 16 MiB | 24.30 GB/s | 8.95 GB/s |
| 64 MiB | 25.77 GB/s | 9.47 GB/s |

The PCIe 4.0 x16 assumption is therefore reasonable for large pinned transfers, but it is not a good small-expert latency model: the 589,824-byte H2D sample measured 63.77 µs, far above the 24.58 µs obtained by dividing bytes by 24 GB/s.

## Cost model versus observed latency

The stock constants in [`tools/freetoken_plus/adaptive_q_star.py`](../tools/freetoken_plus/adaptive_q_star.py) were evaluated at the measured 589,824-byte fixture: 24 GB/s PCIe, 3.2 GB/s SSD, 45 µs GPU kernel, and 120 µs CPU kernel.

| route | model (µs) | observed (µs) | observed / model |
|---|---:|---:|---:|
| GPU resident | 50.85 | 33.19 | 0.65× |
| RAM → GPU | 69.58 | 102.28 | 1.47× |
| RAM → CPU | 134.40 | 798.86 | 5.94× |
| SSD → RAM → GPU | 253.90 | 796.73 | 3.14× |
| SSD → RAM → CPU | 304.32 | 1,356.50 | 4.46× |

The default q★ constants get the broad route preference right for this sample, but materially understate small-transfer setup, AVX2 GEMV, and Windows NVMe service time. Replacing only the constants with the measured stage means gives the following serial estimates: 33.19, 96.96, 798.86, 557.01, and 1,258.91 µs respectively. Those estimates are within 5.5% for RAM → GPU and 7.8% for SSD → RAM → CPU; SSD → RAM → GPU remains 43.0% low because the measured chained route has additional read/transfer synchronization overhead.

## Reproduction

```powershell
python tools/hardware_probe/pcie_probe.py --pageable `
  --output results/hardware/pcie_phase11_pageable.json --iterations 20

cmake --build build --config Debug --target benchmark_cpu_kernels
build/Debug/benchmark_cpu_kernels.exe `
  --type Q4_K_M --isa avx2 --rows 256 --cols 4096 `
  --threads 20 --iterations 100

& 'C:/Program Files/AMD/ROCm/7.1/bin/hipcc.exe' `
  --offload-arch=gfx1101 -O3 tools/benchmark_gpu_paths.hip `
  -o build/Debug/benchmark_gpu_paths.exe
build/Debug/benchmark_gpu_paths.exe `
  --bytes 589824 --iterations 200 `
  --input-file C:/Users/zacha/dreamflash/models/DeepSeek-V4-Flash-80G-imatrix-0731.gguf
```

The SSD-inclusive CPU mode is enabled by adding `--weights-file PATH` to `benchmark_cpu_kernels.exe`; it uses the existing `expert_io` Windows direct-I/O backend and includes the read in the timed call.

## Decision

q★ should select from measured per-machine profiles rather than the current hard-coded constants. On this target, VRAM residency is decisive, pinned-RAM H2D is preferable to AVX2 for the representative matrix, and an SSD miss should prefer the GPU branch only narrowly. A production sign-off still requires replacing the HIP byte-touch kernel with the real quantized GPU GEMV and repeating the route matrix with identical numerical work on both devices.
