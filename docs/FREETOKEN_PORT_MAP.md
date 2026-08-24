# FreeToken → Dreamflash / AMD ROCm Port Map

**Status:** architecture audit and implementation contract
**Audited:** 2026-08-24
**FreeToken checkout:** [184a4f1](https://github.com/FlashML-org/FreeToken/commit/184a4f114d00b7805274841488f2906233b5a961)
**Target:** AMD Radeon RX 7700 XT, 12 GiB VRAM, 16 GiB system RAM, Windows, ROCm 7.1/HIP, gfx1101
**Dreamflash repository:** C:\Users\zacha\repos\Dreamflash

This is the authoritative port map for adopting the useful parts of
[FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken) in Dreamflash.
It is an architecture document, not a claim that the current Dreamflash C
skeleton already implements the runtime described here.

## Executive decision

FreeToken's central idea ports well: keep the complete expert pool in a
canonical host-side representation, keep a small global GPU slot cache, make
residency and routing decisions on the device, and serve cache misses either
by a measured host-to-GPU transfer or by persistent CPU expert workers. The
portable unit is the policy and dataflow, not the CUDA/Triton/Marlin code.

The Dreamflash port must therefore:

1. Keep exact routed expert IDs and exact output merge. No expert dropping,
   approximate routing, or semantic substitution is part of this port.
2. Make the host bank the source of truth. VRAM slots are disposable and can
   be rebuilt at an idle safe point without rereading the checkpoint.
3. Use HIP runtime primitives (hipStream_t, hipEvent_t, hipMemcpyAsync,
   hipHostRegister/hipHostMalloc, HIP Graph) behind a small backend interface.
   Do not scatter CUDA calls through Python or the C++ engine.
4. Make CPU execution a first-class AMD/Windows path. The initial CPU target is
   AVX2 + FMA with a scalar fallback; rocWMMA/hipBLASLt or a custom HIP kernel
   is selected only after measuring the target quantized format.
5. Use full-layer prefill buffering only when the memory budget proves that two
   full layer slabs fit. On a 12 GiB discrete card this may be false after
   dense weights, KV/state, graph scratch, and display headroom; a partial-layer
   fallback is mandatory.
6. Measure the CPU/PCIe split on the actual Windows machine. FreeToken's
   closed-form q* policy is valuable, but its constants are not portable from
   NVIDIA/Linux.

Recommended order: FTW1 and host banks → persistent HIP slot cache →
asynchronous H2D path → CPU executor → hybrid q* scheduler → HIP Graph
replay → elastic KV/cache rebuild → semantic checkpoints and telemetry.

## Evidence and scope

The upstream checkout contains 458 Python/C++/test/documentation files in the
audited source inventory. The deep audit followed the runtime-critical paths
rather than treating model-specific attention implementations as part of the
MoE offload mechanism. The upstream repository does not ship the paper PDF;
the paper was also read from the official [arXiv HTML version](https://arxiv.org/html/2608.16157).

Primary upstream evidence:

- [FreeToken README](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/README.md)
  defines q*-style bandwidth-adaptive CPU/GPU co-execution, full-layer
  double-buffered prefill, global LRU expert caching, graph-compatible
  execution, FTW, semantic checkpoints, and elastic VRAM allocation.
- [FreeToken CLI documentation](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/docs/cli.md)
  describes FTW conversion, bandwidth profiling, cache controls, and the
  offload/cpu/hybrid execution modes.
- [FreeToken installation documentation](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/docs/install.md)
  makes the current NVIDIA/CUDA/Linux restriction explicit.
- [FreeToken paper](https://arxiv.org/html/2608.16157), especially §§3–5,
  supplies the equations, graph-safe control flow, storage layout, semantic
  checkpoint design, and evaluation methodology.

Relevant Dreamflash starting points:

- include/memory_manager.h and src/memory_manager.c already model VRAM,
  host-RAM, and SSD residency, but only track metadata and are not thread safe.
- include/expert_io.h and src/expert_io.c already expose POSIX and Win32
  overlapped expert reads with 4 KiB alignment checks.
- include/pipelined_loader.h and src/pipelined_loader.c provide a two-buffer
  SSD staging skeleton. They do not yet overlap staging with HIP H2D or GPU
  compute.
- include/ds4_discrete_config.h has the initial 12 GiB/16 GiB discrete budget
  constants. They must become runtime inputs, not immutable assumptions.
- tools/hardware_probe/pcie_probe.py already binds HIP or CUDA through a small
  ctypes probe and measures pinned DMA. Extend its method, not its simulation
  assumptions.
- tests/test_ftw1.c and tests/test_cpu_kernels.cpp describe the current FTW1
  and CPU-quant-kernel contract under active development. Their presence is not
  evidence that a linked GPU backend exists yet.

## Common notation and timing model

| Symbol | Meaning |
|---|---|
| L, E | Number of MoE layers and experts per layer |
| k | Routed experts per token, k=6 for the current DeepSeek-V4 target |
| S | Bytes for one complete expert in the selected FTW1/quantized representation |
| m | Distinct missing experts in one decode step after deduplication |
| q | Missing experts fetched to the GPU; m-q are executed by the CPU |
| B_P | Sustained host-RAM → VRAM bandwidth for the real expert gather workload |
| B_H | Standalone CPU expert-read/compute bandwidth in the same byte accounting |
| B_R | CPU bandwidth left under concurrent PCIe traffic; FreeToken models it as max(B_H-B_P, 0) |
| B_P^ov, B_C^ov | Directly measured contended PCIe and CPU bandwidth during overlap |
| T_G(q) | GPU route/transfer/GEMM time for q GPU-served misses and resident hits |
| T_C(m-q) | CPU expert execution time for the remaining misses |
| H_V, H_H | VRAM and host-RAM hit rates |
| C_V | Number of GPU expert slots, floor(M_expert_cache/S) |
| A | I/O alignment, 4096 bytes for FTW1/unbuffered Windows reads |

For an expert miss that is transferred, the first-order cost is:

~~~text
T_gpu_miss ≈ S / B_P + T_gpu_gemm(S)
~~~

For a host-side CPU miss it is:

~~~text
T_cpu_miss ≈ S / B_C + T_cpu_gemv(S)
~~~

B_C is measured CPU bank-read bandwidth, not a guessed DRAM peak. The
scheduler must report components separately; one tok/s number cannot tell
whether a port is bus-bound, disk-bound, CPU-bound, or cache-bound.

## ROCm/Windows invariants

### HIP mapping

| FreeToken/CUDA concept | Dreamflash/ROCm design |
|---|---|
| cudaStream_t | hipStream_t, created nonblocking for compute, transfer, and optional prefetch |
| cudaEvent_t | hipEvent_t with hipEventRecord and hipStreamWaitEvent |
| cudaMemcpyAsync | hipMemcpyAsync; host pointers must be HIP-pinned for genuinely asynchronous DMA |
| cudaMallocHost / cudaHostRegister | hipHostMalloc / hipHostRegister; hipHostGetDevicePointer is optional and capability-probed |
| CUDA Graph / torch.cuda.CUDAGraph | HIP Graph stream capture or explicit hipGraph nodes |
| cudaLaunchHostFunc | hipLaunchHostFunc or a captured HIP Graph host node |
| cudaMemcpyBatchAsync | No assumed direct HIP equivalent; use fixed-shape hipMemcpyAsync nodes or a packed staging buffer |
| CUDA driver stream memops | Optional only; portable synchronization is HIP events plus hipLaunchHostFunc |
| Triton CUDA kernels | C++ HIP kernels or a separately validated AMD compiler path |
| Marlin/NVFP4 CUDA layouts | AMD-native FTW1 formats and custom kernels |

HIP's official [Graph API documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/hipgraph.html)
lists kernel, host, copy, memset, event, and semaphore nodes and documents
stream-capture restrictions. Allocation and other synchronous runtime calls
cannot be introduced during capture; buffers and descriptors must exist before
capture. The [HIP asynchronous execution documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-7.0.0/how-to/hip_runtime_api/asynchronous.html)
also requires pinned host memory for useful host/device overlap.

### Target-specific constraints

AMD documents the RX 7700 XT as RDNA3 gfx1101 with 12 GiB VRAM in its
[GPU specifications](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html)
and lists it in the [Windows HIP SDK support table](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/shared/hipsdk/reference/system-requirements.html).
The exact ROCm 7.1/HIP SDK installed on the target still has to be probed at
startup because Windows support is a component subset and may differ from the
latest documentation.

Pinned memory is a scarce OS/driver resource on a 16 GiB Windows machine.
Keep the complete canonical bank pageable or lightly locked when necessary,
and reserve a bounded ring of HIP-pinned staging buffers for PCIe. Registering
the entire model pool is an optimization, not a correctness requirement. The
[HIP host-memory guide](https://rocm.docs.amd.com/projects/HIP/en/docs-7.14.0/how-to/hip_runtime_api/memory_management/host_memory.html)
and [HIP memory API](https://rocm.docs.amd.com/projects/HIP/en/docs-7.0.2/doxygen/html/group___memory.html)
cover page locking, hipHostRegister, and mapped host pointers.

Do not make mapped system memory the normal GPU expert source on this discrete
card. A mapped pointer can avoid an explicit copy but generally pays much
higher uncached/PCIe access latency than a VRAM slot. Use explicit H2D DMA for
GPU-served misses; reserve mapped pointers for a measured emergency fallback.

gfx1101 is a rocWMMA-supported RDNA3 target; see the [rocWMMA documentation](https://rocm.docs.amd.com/projects/rocWMMA/en/latest/).
The Windows [hipBLAS installation guide](https://rocm.docs.amd.com/projects/hipBLAS/en/latest/install/Windows_Install_Guide.html)
uses rocBLAS and does not provide a CUDA/cuBLAS fallback. For small decode
GEMVs, benchmark a custom HIP kernel against rocWMMA/hipBLASLt rather than
assuming a large-GEMM library is optimal.

---

## 1. q*: bandwidth-adaptive CPU–GPU co-execution

### FreeToken mechanism and source

FreeToken turns every decode step into a device-side classification of missing
experts. OffloadMoeCache.ensure_experts_hybrid delegates to
moe/offload_kernels.py:ensure_experts_hybrid; the CPU reference is
_ensure_experts_hybrid_cpu and the graph-safe implementation is
_ensure_experts_hybrid_kernel. The kernel rewrites each routed expert ID to
either a physical GPU slot or -1 for the CPU branch. The layer submits the CPU
branch before the GPU branch in layers/moe.py:_decode_hybrid.

Source: [offload_kernels.py#L19-L60](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_kernels.py#L19-L60),
[offload_kernels.py#L128-L189](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_kernels.py#L128-L189),
[offload_kernels.py#L290-L411](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_kernels.py#L290-L411),
and [layers/moe.py#L325-L372](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/layers/moe.py#L325-L372).

For m missing experts of size S, FreeToken models:

~~~text
T_fill(q) ≈ q S / B_P
T_cpu(m-q) ≈ (m-q) S / (B_H - B_P)
q* ≈ m B_P / B_H
~~~

after balancing branches. Exposed branch time is the maximum, not their sum.
The implementation rounds q*, retains at least one GPU fill when possible, and
supports a fixed fetch cap or a Q16 fraction.

### Problem solved

Sending every miss over PCIe wastes CPU capacity, while executing every miss
on the CPU wastes GPU capacity. A fixed q is wrong when quant format, batch
size, CPU thread count, or PCIe contention changes.

### Dreamflash applicability

**High value; port after the basic GPU cache and CPU executor.** The equation
is applicable, but NVIDIA/Linux constants are not. Use overlap measurements:

~~~text
q*_overlap = round(m B_P^ov / (B_P^ov + B_C^ov))
~~~

If B_C^ov is zero or CPU execution is slower than the transfer path, clamp
toward q=m. If the CPU is substantially faster, allow q<m; never hard-code
half CPU/half GPU.

### Required AMD/ROCm equivalent

- Write a HIP C++ kernel equivalent to _ensure_experts_hybrid_kernel. It
  receives fixed-shape routed IDs, slot_for_id, usage/epoch arrays, a fixed-cap
  fetch policy, and a device-side active count.
- Produce fixed-shape GPU and CPU ID lists, padding unused entries with a
  sentinel. Pass counts in device scalars so the plan stays graph-capturable.
- Run the CPU branch from pinned input/output descriptors while the HIP
  transfer stream fills selected GPU slots.
- Use AVX2 for CPU fallback. rocWMMA or hipBLASLt is for the GPU branch, not
  CPU fallback.

### Expected benefit and latency model

~~~text
T_layer(q) ≈ T_route + max(T_G(q), T_C(m-q), T_P(q)) + T_merge
T_G(q) ≈ T_gpu_hit + q S / B_P^ov + T_gpu_gemm(q)
T_C(m-q) ≈ (m-q) S / B_C^ov + T_cpu_gemv(m-q)
~~~

Evaluate q* and neighboring integers. Benefit is the measured ratio of q=0,
q=m, and q* at identical routing traces.

### Difficulty

**High.** It combines device-side dynamic planning, stable graph shapes, CPU
task submission, exact result merging, and target-specific profiling.

### Dreamflash C++/Python API

~~~cpp
struct qstar_profile {
    double pcie_gbs_overlap;
    double cpu_gbs_overlap;
    uint32_t max_gpu_fetch;
    uint16_t fetch_fraction_q16;
    uint64_t profile_epoch;
};

uint32_t dreamflash_choose_gpu_fetch(
    const qstar_profile&, uint32_t missing_count, uint32_t batch);
~~~

Expose the same policy as EngineConfig.moe_hybrid_fetch_fraction and
ExpertCache.plan_hybrid(missing_ids, profile). The plan owns gpu_ids, cpu_ids,
and counts without reallocating during graph capture.

### Benchmark required

Run a real routed decode trace on the RX 7700 XT at q=0, q=m, q*, q*±1,
and fixed caps. Measure standalone and simultaneous CPU/PCIe bandwidth,
latency p50/p95, CPU utilization, H2D bytes, and exact output agreement.
Repeat for every Dreamflash quant format and batch size. The selected q should
be within 5% of the best measured integer q for the same workload, or telemetry
must explain why the profile is stale.

## 2. Global expert caching

### FreeToken mechanism and source

OffloadMoeCache creates one slot table for all layers. Logical IDs are flattened
as layer_id * num_experts + expert_id; slot_for_id maps logical IDs to physical
slots and id_of_slot maps back. ensure_experts performs device-side lookup,
replacement, and in-place route rewrite. The same cache is shared by every
OffloadMoELayer.

Source: [offload_cache.py#L86-L225](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_cache.py#L86-L225),
[offload_cache.py#L761-L790](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_cache.py#L761-L790),
and [offload_kernels.py#L19-L40](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_kernels.py#L19-L40).

### Problem solved

Per-layer caches waste slots when the working set is skewed across layers and
can reload the same expert under different local slot numbers. A global pool
lets the actual (layer, expert) access stream determine residency.

### Dreamflash applicability

**High value and compatible with the existing design.** The current
ds4_memory_manager already uses flattened bounded keys and LRU metadata, but it
has no data buffers, no in-use/generation protection, and no GPU remap kernel.
It should become policy metadata under a real HIP cache, not be discarded or
mistaken for one.

### Required AMD/ROCm equivalent

- Allocate one persistent hipMalloc/HIP tensor arena for C_V slots per bank,
  with a stable base pointer for captured graphs.
- Keep device arrays slot_for_id[L*E], id_of_slot[C_V], last_used[C_V],
  generation[C_V], and active[C_V].
- Use a HIP kernel to flatten IDs, deduplicate them for the current layer, and
  rewrite them to slots. A host map is an eager/reference path only.
- Treat each bank (gate, up, down, scales, metadata) as one logical expert. A
  slot is valid only when every bank generation agrees.

### Expected benefit and latency model

With H_V global VRAM hit rate and H_H host-RAM hit rate:

~~~text
bytes_H2D ≈ k L S (1 - H_V - H_H)
bytes_SSD ≈ k L S (1 - H_V - H_H)   // before host-bank warmup
T_expert ≈ k L [H_V T_G + H_H(S/B_P + T_G)
              + (1-H_V-H_H)(T_SSD + S/B_P + T_G)]
~~~

Cache capacity is C_V=floor(M_expert_cache/S) only after summing every bank's
row bytes and alignment padding. Compare global and separate-layer hit rates at
equal total bytes.

### Difficulty

**Medium-high.** The policy is simple; generation-safe multi-bank storage and
graph-stable remapping are the hard parts.

### Dreamflash C++/Python API

~~~cpp
struct ExpertId { uint32_t layer; uint32_t expert; };
struct CachePlan { device_buffer gpu_ids, cpu_ids, counts, victims; };

CachePlan ensure(const DeviceExpertIds&, hipStream_t stream);
void commit_copies(const CachePlan&, hipStream_t transfer_stream);
void mark_complete(const CachePlan&, hipEvent_t event);
void rebuild(uint32_t new_slots, SafePoint);
~~~

Provide a Python ExpertCache wrapper backed by this class. Preserve the current
C ABI for metadata tests, but add explicit model geometry instead of fixed
64×512 limits.

### Benchmark required

Replay real per-layer routing traces against global and per-layer LRU caches at
the same byte budget. Report hit rate, H2D bytes, evictions, active-eviction
violations, slot-map correctness, and decode p50/p95. Include a uniform trace.

## 3. Host-RAM expert cache

### FreeToken mechanism and source

The host bank is the canonical full expert pool. set_bank_sources attaches
per-layer bank tensors, HostBank owns lazy storage, and PinPipeline overlaps
file reads with host registration. Pin-after-fill avoids registering a huge
untouched anonymous mapping before it has data. The CPU executor reads the same
bank representation.

Source: [host_banks.py#L1-L110](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/host_banks.py#L1-L110),
[host_banks.py#L140-L224](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/host_banks.py#L140-L224),
and [offload_cache.py#L263-L316](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_cache.py#L263-L316).

### Problem solved

The complete model does not fit in 12 GiB VRAM. A warm host bank turns an SSD
miss into a host-to-GPU transfer and gives the CPU executor a local source.

### Dreamflash applicability

**Highest priority for this target.** With 16 GiB total RAM, the host pool
cannot be sized by all remaining RAM without starving Windows, the model
process, and staging. Use three host states: canonical pageable/locked storage,
a bounded HIP-pinned staging ring, and optional registered bank windows.

### Required AMD/ROCm equivalent

- Keep ExpertBankSource in FTW1 order. Use hipHostMalloc for bounded staging
  buffers and hipHostRegister for filled windows when registration succeeds.
- Make device_ptr optional. If hipHostGetDevicePointer is unavailable or
  benchmarks poorly, return an explicit copy-required state.
- Port POSIX mmap/O_DIRECT to Windows file mapping or aligned ReadFile/overlapped
  I/O. The existing Dreamflash Win32 backend is a starting point.
- Use _aligned_malloc/VirtualAlloc for 4 KiB-aligned unbuffered buffers and
  unregister before freeing.
- Enforce a registration budget. A registration failure must reduce
  concurrency, not silently make a copy blocking.

### Expected benefit and latency model

Let H_H be warm host-RAM hit rate and T_D=S/B_SSD:

~~~text
T_host_hit ≈ S/B_P + T_gpu_gemm
T_ssd_miss ≈ T_D + S/B_P + T_gpu_gemm
E[T_miss] ≈ H_H T_host_hit + (1-H_H) T_ssd_miss
~~~

For CPU-served misses, replace H2D with host access and CPU GEMV. Host-cache
value is avoided SSD time plus the RAM pressure cost.

### Difficulty

**Medium-high.** The memory policy is straightforward; Windows pinning,
overlapped I/O, and limited RAM are operationally difficult.

### Dreamflash C++/Python API

~~~cpp
enum class HostResidency { Pageable, Locked, HipPinned, MappedOptional };

struct HostBankSource {
    const void* base;
    size_t bytes;
    size_t row_bytes;
    HostResidency residency;
    uint64_t generation;
};

class HostExpertPool {
public:
    bool load_layer(uint32_t layer, const Ftw1Index&, ExpertIoContext&);
    bool register_window(void* ptr, size_t bytes);
    void unregister_window(void* ptr, size_t bytes);
    HostBankSource source(uint32_t layer, BankKind) const;
    size_t pinned_bytes() const;
};
~~~

Python exposes host_cache_bytes, pin_budget_bytes, and
host_residency_policy={auto,pageable,registered}. Python-owned temporary
buffers must never be passed to a persistent worker.

### Benchmark required

On Windows measure 1/4/16/64 MiB expert gathers with pageable, hipHostMalloc,
hipHostRegister, and mapped pointers; measure H2D and D2H independently.
Measure registration time, available pinned bytes, SSD cold/warm bandwidth,
CPU bank-read bandwidth, and failure behavior when pinning exceeds limits.

## 4. GPU expert residency

### FreeToken mechanism and source

OffloadMoeCache.set_bank_sources creates per-bank GPU slot storage. The cache
can be rebuilt in place, and materialize_layer/copy_missing populate slots
before expert GEMM. cache_budget.py computes slots from every bank's byte size.

Source: [offload_cache.py#L263-L457](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_cache.py#L263-L457),
[offload_cache.py#L926-L955](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_cache.py#L926-L955),
and [cache_budget.py#L17-L95](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/engine/cache_budget.py#L17-L95).

### Problem solved

VRAM residency removes repeated PCIe transfers for hot experts and makes GPU
GEMM a stable slot-indexed operation suitable for graph capture.

### Dreamflash applicability

**High value, but 12 GiB makes cache sizing a hard constraint.** The current
discrete budget header reserves dense/non-routed weights, KV, scratch, display
headroom, and staging. That formula must be the single source of truth.

### Required AMD/ROCm equivalent

- Allocate stable slot arenas with hipMalloc or a pre-created HIP memory pool.
  Do not allocate/free a slot during graph capture.
- Commit a slot only after all bank copies and scale metadata are complete; use
  per-slot generations and hipEvent_t when copies span streams.
- Select GPU kernels by Dreamflash format. IQ2_XXS, IQ3_XXS, Q2_K, Q4_K_M,
  and Q8_0 are current CPU-test formats; no NVIDIA Marlin layout is AMD-native.
- Prefer custom HIP decode kernels for small expert GEMVs; benchmark rocWMMA
  and hipBLASLt for larger prefill grouped GEMMs.

### Expected benefit and latency model

~~~text
C_V = floor(M_expert_cache /
            (S_gate + S_up + S_down + S_scales + padding))
T_GPU ≈ H_V T_gemm_hit + (1-H_V)(S/B_P + T_gemm_after_fill)
~~~

A cache-size sweep must report H_V(C_V) from a real routing trace. The
derivative dH_V/dC_V tells whether moving bytes from KV to experts is useful.

### Difficulty

**Medium-high.** Stable multi-bank allocation, generation checks, and
allocator/graph interaction are the risk points.

### Dreamflash C++/Python API

~~~cpp
struct GpuSlotArena {
    uint32_t slot_count;
    size_t bytes_per_slot;
    std::vector<void*> bank_bases;
    hipStream_t compute_stream;
    hipStream_t transfer_stream;
};

bool allocate_slot_arena(GpuSlotArena&, const CacheBudget&, int device);
bool resize_slot_arena(GpuSlotArena&, uint32_t new_slots, SafePoint);
~~~

Engine.resize_runtime_cache calls resize only from the idle runtime-rebuild
path and reports actual bytes and slots.

### Benchmark required

Sweep slots from one expert per layer through the largest safe budget. Measure
hit rate, H2D bytes, slot-fill time, decode latency, graph memory, allocator
fragmentation, and OOM margin. Verify that an in-use slot is never overwritten.

## 5. Expert replacement and hotness tracking

### FreeToken mechanism and source

The base policy is global LRU. The device-side hybrid kernel keeps a monotonic
step/usage value, protects active owners, chooses least-recently-used victims
in one pass, updates logical/physical maps, and records current recency.
decode_routing_stats provides working-set and skew diagnostics.

Source: [offload_kernels.py#L128-L189](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_kernels.py#L128-L189),
[offload_kernels.py#L290-L411](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_kernels.py#L290-L411),
and [offload_cache.py#L894-L924](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_cache.py#L894-L924).

### Problem solved

The cache is smaller than the expert pool. Poor replacement causes thrashing,
repeated PCIe traffic, and can evict an expert still used by the current batch.

### Dreamflash applicability

**Port LRU first; add hotness extensions only after real traces exist.** A
static hot list does not replace per-session recency. The policy must be
global, generation-safe, and aware of multi-stream use.

### Required AMD/ROCm equivalent

- Store last_used_epoch and an optional saturating frequency counter in device
  memory. Use a 64-bit host epoch or a wrap-safe 32-bit device epoch.
- Generate an active bitset from the current routed batch before victim
  selection. Never evict an active owner or an unfinished copy/GEMM slot.
- Start with score = recency. Later allow
  score = w_r recency + w_f frequency - w_c copy_cost + w_p prefetch_value.
- Keep selection in the HIP kernel for graph replay; eager host selection is a
  debug/reference path only.

### Expected benefit and latency model

~~~text
score(s) = w_r R(s) + w_f F(s) - w_c C_copy(s) + w_p P_next(s)
E[T] = T_compute + bytes_reloaded/B_P + evictions_active*T_stall
~~~

Minimize expected reload/stall time, not an abstract hit rate when expert sizes
or formats differ. Use LRU/LFU/LRU-K/Belady only as trace baselines.

### Difficulty

**Medium.** The first LRU path is moderate; graph-safe device-side cost-aware
replacement is high.

### Dreamflash C++/Python API

~~~cpp
enum class ReplacementPolicy { Lru, LruK, Lfu, CostAware };
struct ReplacementConfig {
    ReplacementPolicy policy;
    float w_recency, w_freq, w_copy, w_prefetch;
};

void record_routes(DeviceRouteStats&, hipStream_t);
void select_victims(const DeviceRouteStats&, const ReplacementConfig&, hipStream_t);
~~~

Expose policy name and profile epoch in telemetry so a benchmark is reproducible.

### Benchmark required

Replay measured routing traces at every capacity. Compare hit rate, H2D
bytes, evictions, active-slot violations, kernel time, and policy regret
against an offline oracle. A policy change needs improvement on at least two
workload families without correctness or synchronization regressions.

## 6. CPU execution of experts versus transfer-to-GPU

### FreeToken mechanism and source

CpuMoeExecutor owns persistent C++ workers, pinned input/output buffers,
format-specific dequant/GEMV kernels, and a submit/sync handshake. The layer
calls decode_submit for the CPU branch before the GPU branch, then merges exact
CPU and GPU routed outputs.

Source: [cpu_executor.py#L143-L318](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/cpu_executor.py#L143-L318),
[cpu_executor.py#L538-L600](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/cpu_executor.py#L538-L600),
[cpu_moe_ext.cpp#L1-L16](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/kernel/csrc/cpu_moe/cpu_moe_ext.cpp#L1-L16),
and [cpu_moe_ext.cpp#L1574-L1668](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/kernel/csrc/cpu_moe/cpu_moe_ext.cpp#L1574-L1668).

### Problem solved

Small or cold expert transfers can take longer than a CPU dequantized GEMV,
especially under PCIe contention. CPU execution is also the correct fallback
when a bank cannot be pinned or a GPU format kernel is unavailable.

### Dreamflash applicability

**Required for the target.** The current CPU quant tests point toward this
fallback. A CPU option must not mean “synchronously transfer to GPU”.

### Required AMD/ROCm equivalent

- Port the worker ABI to C++17/clang-cl or MSVC-compatible C++ and keep public
  interfaces independent of CUDA/HIP types.
- Use AVX2 + FMA as the guaranteed x86 path; detect AVX512/BF16 only when
  supported. Keep scalar reference code for tests.
- Use hipLaunchHostFunc for graph-safe submit/sync callbacks. A HIP stream
  memory-operation handshake is optional after probing; never load nvcuda.dll
  or call cuStreamWriteValue64.
- Use stable task descriptors and pinned x/ID/output buffers. The callback only
  sets a flag or queues a preallocated task; it does not allocate, call HIP,
  or touch Python.

### Expected benefit and latency model

~~~text
cost_GPU(e) = S_e/B_P^ov + T_gpu_gemm(e)
cost_CPU(e) = S_e/B_C^ov + T_cpu_gemv(e)
route(e) = argmin(cost_GPU(e), cost_CPU(e))
T_hybrid ≈ max(sum(cost_GPU for GPU misses),
               sum(cost_CPU for CPU misses),
               T_route + T_merge)
~~~

The batch scheduler may constrain the choice to one q for graph shape stability.

### Difficulty

**High.** Persistent workers, exact format kernels, callback ordering, and
Windows CPU affinity all need independent tests.

### Dreamflash C++/Python API

~~~cpp
struct CpuExpertTask {
    const void* input;
    const uint32_t* expert_ids;
    uint32_t count;
    const HostBankSource* banks;
    void* output;
    uint64_t generation;
};

class CpuExpertExecutor {
public:
    bool start(const CpuExecutorConfig&);
    CpuTaskHandle submit(const CpuExpertTask&, hipStream_t ordering_stream);
    bool wait(CpuTaskHandle);
    CpuExecutorStats stats() const;
};
~~~

Python binds submit/wait/stats only. It must never pass Python-owned temporary
buffers into a persistent worker. Engine exposes moe_backend=gpu|cpu|hybrid.

### Benchmark required

For every quant format, compare CPU, GPU, and hybrid on identical IDs,
activations, and batches. Check numerical tolerance against a dequantized
reference, then measure throughput, p50/p95, CPU cores, H2D bytes, and queue wait.
Include CPU-only operation when HIP is absent.

## 7. Asynchronous transfer scheduling

### FreeToken mechanism and source

FreeToken uses a dedicated prefill copy stream, ready/release events, pinned
host banks, a fused multi-bank copy plan, and (on CUDA 13) one
cudaMemcpyBatchAsync for coalesced expert runs. PinPipeline overlaps file reads
with host registration. The current Dreamflash pipelined_loader overlaps only
SSD staging and commits through a blocking wait.

Source: [offload_cache.py#L524-L759](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_cache.py#L524-L759),
[fast_index_copy.py#L153-L185](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/kernel/fast_index_copy.py#L153-L185),
[batch_memcpy.py#L14-L69](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/kernel/batch_memcpy.py#L14-L69),
and [host_banks.py#L140-L192](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/host_banks.py#L140-L192).

### Problem solved

Serial SSD read → H2D copy → GPU compute exposes all three latencies. A
scheduler should stage the next request while the current request is consumed.

### Dreamflash applicability

**High value.** Extend the existing two-buffer loader into storage, host
staging, and HIP transfer stages. The current prefetch/commit names are a useful
surface but need explicit stream/event ownership and multiple in-flight requests.

### Required AMD/ROCm equivalent

- Create nonblocking hipStream_t objects for compute, H2D, and optional D2H.
- Use hipMemcpyAsync from HIP-pinned staging buffers. Enqueue fixed lists of
  copies or pack rows into one contiguous staging slab.
- Use hipEventRecord on transfer and hipStreamWaitEvent on compute. Keep at
  least two staging slabs; increase to three only if storage latency requires.
- Use Win32 overlapped reads/IOCP to fill the next host slab. Storage completion
  and HIP completion are distinct states.
- In graphs, pre-create copy nodes for the maximum entry count and use a
  device count/mask. If node updates are unreliable on the installed SDK, use
  eager transfer plans for misses.

### Expected benefit and latency model

For N sequential chunks with storage, transfer, and compute times t_S, t_P, t_G:

~~~text
serialized:       T_N = N(t_S + t_P + t_G)
3-stage pipeline:  T_N ≈ t_S + t_P + t_G + (N-1) max(t_S,t_P,t_G)
~~~

Double buffering reduces a two-stage service toward max(t_S,t_P), subject to
startup/drain and queue depth.

### Difficulty

**High.** It spans Win32 I/O, pinned buffers, HIP streams/events, and lifetime
management across three asynchronous subsystems.

### Dreamflash C++/Python API

~~~cpp
struct TransferRequest {
    ExpertId id;
    Ftw1Block block;
    void* host_staging;
    void* device_slot;
    size_t bytes;
    uint64_t generation;
};

class AsyncExpertScheduler {
public:
    bool submit_storage(TransferRequest&&);
    bool submit_h2d(TransferRequest&, hipStream_t);
    bool wait_ready(const TransferRequest&, hipStream_t compute);
    SchedulerStats snapshot() const;
};
~~~

Python retains opaque request handles. It must not poll a HIP event from the
interpreter for every expert.

### Benchmark required

Measure pipeline depth 1/2/3, storage queue depth, H2D stream count, and
staging size using real FTW1 blocks. Verify steady-state time approaches
max(t_S,t_P,t_G) and no buffer is reused before both storage and HIP events
complete. Record p50/p95.

## 8. Overlap between CPU compute, GPU compute, and PCIe

### FreeToken mechanism and source

FreeToken submits CPU work before the GPU branch. Its benchmark has a specific
simultaneous CPU-MoE plus PCIe-gather measurement, and the q* profile uses the
overlapped bandwidth ratio when available.

Source: [layers/moe.py#L325-L372](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/layers/moe.py#L325-L372),
[benchbw.py#L494-L583](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/benchbw.py#L494-L583),
and [bench_profile.py#L107-L139](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/bench_profile.py#L107-L139).

### Problem solved

The CPU branch and H2D/GPU branch are independent until exact output merge. If
the engine waits for one before starting the other, q* loses its purpose.

### Dreamflash applicability

**Required for useful hybrid results.** Windows scheduler jitter and WDDM DMA
behavior make this a measured property. Build eager overlap before graph capture.

### Required AMD/ROCm equivalent

- CPU workers operate on host-pinned input/output descriptors.
- H2D copies run on a HIP transfer stream; GPU GEMV/GEMM runs on compute.
- Submit CPU work before the GPU launch, then wait once at merge.
- A graph host node only sets/consumes preallocated task flags. It cannot call
  HIP APIs or perform unbounded I/O.
- Capture the common path with fixed maximum route counts; use eager mode for
  unusual shapes.

### Expected benefit and latency model

~~~text
T_serial   = T_cpu(m-q) + T_pcie(q) + T_gpu(q)
T_overlap  ≈ T_fixed + max(T_cpu(m-q), T_pcie(q)+T_gpu(q)) + T_merge
~~~

The real max is widened by CPU/PCIe contention and callback scheduling.
Telemetry must report each component.

### Difficulty

**High.** Correct stream dependencies and CPU callback behavior are more
important than the kernel arithmetic.

### Dreamflash C++/Python API

~~~cpp
struct OverlapHandle {
    hipEvent_t gpu_ready;
    hipEvent_t transfer_ready;
    CpuTaskHandle cpu_task;
};

OverlapHandle submit_hybrid(const HybridPlan&, hipStream_t compute,
                            hipStream_t transfer, CpuExpertExecutor&);
void merge_hybrid(const OverlapHandle&, hipStream_t compute);
~~~

Expose overlap_mode=auto|on|off for diagnostics. Auto disables overlap when
profiling proves CPU is slower or the host-node capability probe fails.

### Benchmark required

Compare serialized, two-stream eager, and graph/eager hybrid modes with the
same route list. Use HIP events and Windows high-resolution counters for a
stage timeline. Require lower exposed branch time, exact output, and no worker
starvation.

## 9. Full-layer buffering

### FreeToken mechanism and source

During prefill FreeToken reserves two full-layer buffer regions, snapshots the
beginning-of-chunk residency map, prefetches layer l+1 while layer l computes,
and swaps buffers by parity. Resident experts can use D2D copies; misses are
coalesced from host banks. If two full layers do not fit, it falls back to split
or on-demand loading.

Source: [offload_cache.py#L524-L620](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_cache.py#L524-L620),
[offload_cache.py#L664-L759](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_cache.py#L664-L759),
and [layers/moe.py#L374-L423](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/layers/moe.py#L374-L423).

### Problem solved

Prefill has enough work to hide the next layer's transfer, but only if the
next layer is ready as a coherent execution window. Per-expert synchronous
loads cause a transfer-launch storm.

### Dreamflash applicability

**Conditional.** With the current estimated expert size of roughly 6.75 MiB
and 256 experts, two complete layer slabs are about 3.4 GiB before dense
weights, KV/state, graph scratch, and display headroom. The runtime must decide
from actual FTW1 row sizes.

### Required AMD/ROCm equivalent

- Allocate two persistent hipMalloc layer slabs only when
  2*layer_bytes + KV + state + scratch + reserve <= free VRAM.
- Use a transfer stream and ready/release hipEvent_t pair per slab.
- For host hits, enqueue bank copies; for cache hits, use D2D only when cheaper
  than rematerialization or slot alias.
- If full-layer mode fails budget, use one layer, a K-expert micro-window, or
  ordinary global slots with a staging ring. Report the fallback mode.

### Expected benefit and latency model

~~~text
without overlap:       t_chunk ≈ t_G + t_F
two full buffers:       t_chunk ≈ max(t_G,t_F) + startup/drain
~~~

Benefit is bounded by min(t_G,t_F) and disappears when the slab does not fit or
another stage already hides the transfer.

### Difficulty

**High/conditional.** The dataflow is clear, but the memory tradeoff and
fallback matrix are specific to the 12 GiB target.

### Dreamflash C++/Python API

~~~cpp
enum class PrefillBufferMode { FullLayer, OneLayer, ExpertWindow, OnDemand };
struct PrefillWindowConfig {
    PrefillBufferMode mode;
    uint32_t window_experts;
    size_t layer_bytes;
};

class HipPrefillWindow {
public:
    bool begin_chunk(hipStream_t compute);
    bool prefetch_layer(uint32_t layer, hipStream_t transfer);
    bool wait_layer(uint32_t layer, hipStream_t compute);
    void release_layer(uint32_t layer, hipStream_t compute);
};
~~~

EngineConfig.moe_prefill_overlap is auto|full|window|off; status reports the
mode and allocated bytes.

### Benchmark required

Measure prefill throughput and p50/p95 chunk time for full-layer, one-layer,
expert-window, and on-demand modes at multiple contexts. Verify no slab is
evicted while a GEMM reads it and no graph rebuild loop occurs.

## 10. Fast weight format: FTW and Dreamflash-FTW1

### FreeToken mechanism and source

FTW is a runtime-oriented container. It stores aligned contiguous regions,
supports shards, preserves metadata, and can write per-layer expert-bank
entries so layers stream independently. The logical bank leading dimension is
layer*E+expert; rows across all bank tensors together form one complete expert.
The converter writes each completed layer without retaining the entire model.

Source: [ftw.py#L1-L30](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/checkpoint/ftw.py#L1-L30),
[ftw.py#L48-L65](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/checkpoint/ftw.py#L48-L65),
[ftw.py#L108-L331](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/checkpoint/ftw.py#L108-L331),
[ftw.py#L404-L570](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/checkpoint/ftw.py#L404-L570),
and [convert.py#L163-L301](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/checkpoint/convert.py#L163-L301).

### Problem solved

Scattered safetensors experts cause many opens, metadata lookups, and repacking
passes. A fast-weight format makes runtime byte layout the disk layout.

### Dreamflash applicability

**Foundational.** tests/test_ftw1.c describes a useful contract: 4 KiB
alignment, O(1) layer/expert lookup, contiguous blocks, tensor descriptors,
and a hot-clustered flag. The format should be finalized before the HIP cache
depends on it.

### Dreamflash-FTW1 layout

The FTW1 container is a storage envelope around canonical Dreamflash quant data,
not an NVIDIA-specific GPU format:

~~~text
file header: fixed, versioned, endian marker, geometry, quant IDs
index table [layer][expert] -> block_offset, block_bytes, tensor_dir, hot_rank
aligned expert block:
    block header
    tensor directory: name/kind/offset/bytes/shape/quant metadata
    ffn_gate / ffn_up / ffn_down / scales / auxiliary data
    zero padding to 4096-byte boundary
~~~

Required invariants:

- block offset, block bytes, file reads, and unbuffered buffers are multiples
  of A=4096;
- an expert block contains every bank needed by CPU or GPU execution;
- lookup rejects invalid keys instead of aliasing them;
- metadata records quant type, group size, shapes, bank offsets, and a model
  fingerprint;
- hot clustering is only a file-placement hint; LRU remains runtime policy;
- no CUDA pointer, SM-specific tile, or driver handle is serialized.

### Required AMD/ROCm equivalent

Store a CPU-readable canonical quant format (Q2_K, Q4_K_M, Q8_0, IQ formats,
or a future AMD-approved FP4). The HIP backend may consume it directly or
create a bounded device staging layout. Do not make nvfp4_marlin or other
SM-specific representations the only source.

### Expected benefit and latency model

~~~text
T_read ≈ seek_or_queue_overhead + ceil(n/A) A / B_storage
T_load_native ≈ T_read + T_pin/register
T_repack_then_load ≈ T_read + T_repack + T_pin + T_H2D
~~~

FTW1 removes repeated repack and metadata overhead and improves storage queue
efficiency; it does not speed up PCIe or GPU compute by itself.

### Difficulty

**Medium-high.** The on-disk contract is manageable; versioning, corruption
handling, and direct use by both CPU and HIP paths require care.

### Dreamflash C++/Python API

The current test names are a good C surface:

~~~c
int ftw1_open(const char*, expert_io_backend_type_t, uint32_t, ftw1_file_t**);
int ftw1_lookup_expert(const ftw1_file_t*, uint32_t layer, uint32_t expert,
                       ftw1_expert_info_t*);
int ftw1_read_expert_block(const ftw1_file_t*, uint32_t layer, uint32_t expert,
                           void* aligned_dst, size_t dst_bytes, size_t* read_bytes);
~~~

Add ftw1_read_layer_bank, ftw1_get_quant_schema, and a bounded zero-copy
Ftw1BlockView only after bounds and generation checks are complete. Python
loads the index once and passes opaque block descriptors to HostExpertPool.

### Benchmark required

Convert a representative model to FTW1 and compare startup memory, conversion
time, random lookup, cold/warm block bandwidth, queue depth, and CPU/GPU
execution against scattered source files. Validate malformed headers, unaligned
offsets, truncation, fingerprints, and invalid key lookups.

## 11. Graph-compatible execution

### FreeToken mechanism and source

FreeToken allocates stable graph buffers, warms the offload cache before
capture, captures fixed batch-size graphs, and performs route classification,
copy planning, CPU host-node submission, GPU execution, and result copies in a
graph-safe shape. Dynamic values use fixed buffers rather than changing graph
topology on every token.

Source: [engine/graph.py#L23-L217](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/engine/graph.py#L23-L217),
[offload_kernels.py#L290-L411](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_kernels.py#L290-L411),
and [cpu_moe_ext.cpp#L1961-L1966](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/kernel/csrc/cpu_moe/cpu_moe_ext.cpp#L1961-L1966).

### Problem solved

Decode has many small kernels, events, and dynamic expert decisions. Graph
replay reduces launch/Python dispatch overhead while retaining exact routing.

### Dreamflash applicability

**High benefit after eager correctness.** HIP Graph is the mapping, but Windows
and ROCm 7.1 support must be capability-probed. Graph is an optimization with
an eager fallback, not a startup prerequisite.

### Required AMD/ROCm equivalent

- Use hipStreamBeginCapture/hipStreamEndCapture or explicit
  hipGraphCreate/hipGraphAddKernelNode/hipGraphAddMemcpyNode/
  hipGraphAddHostNode, then hipGraphInstantiate and hipGraphLaunch.
- Preallocate route IDs, slot maps, copy descriptors, CPU task descriptors,
  counts, staging, and graph scratch. No hipMalloc, blocking hipMemcpy,
  device synchronization, or Python allocation inside capture.
- Host nodes only enqueue or flag preallocated CPU work. They cannot call HIP
  APIs or perform unbounded I/O.
- Use fixed maximum experts/requests and device counts. If the SDK cannot
  update captured copy/host nodes, capture only compute and transfer eagerly.
- Destroy and recapture graphs whenever cache geometry, KV pages, state pool
  addresses, or buffer modes change.

### Expected benefit and latency model

~~~text
T_eager ≈ T_compute + T_copy + N_launch t_launch + T_python_dispatch
T_graph  ≈ T_compute + T_copy + t_graph_launch + T_graph_sync
~~~

Benefit is small when SSD/PCIe dominates and larger when launch overhead is
visible. Report both.

### Difficulty

**High.** HIP Graph semantics, host nodes, fixed pointers, and cache rebuild
invalidations all interact.

### Dreamflash C++/Python API

~~~cpp
enum class GraphMode { Off, EagerCapture, Replay };

class HipGraphRunner {
public:
    bool capture(const CaptureShape&, const RuntimeBuffers&, const RuntimePlan&);
    bool replay(const BatchInputs&);
    void destroy();
    GraphMode mode() const;
};
~~~

RuntimePlan owns buffers for the graph lifetime; a cache rebuild invalidates
the old graph before any allocation is reused.

### Benchmark required

Validate eager vs HIP Graph output equality, capture with H2D copy nodes,
capture with a CPU host node, replay for many steps, and fallback on unsupported
nodes. Measure p50/p95, launch count, capture time, graph memory, and rebuild
correctness on Windows.

## 12. Elastic VRAM allocation between expert cache and KV/state

### FreeToken mechanism and source

plan_cache_budget reserves KV pages first, computes bytes per expert slot, then
fills remaining VRAM with the global expert cache subject to a minimum and
backend cap. Engine.rebuild_runtime_cache tears down graphs, resizes the MoE
cache and KV/state pools at an idle safe point, and recaptures without reloading
host banks.

Source: [cache_budget.py#L17-L131](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/engine/cache_budget.py#L17-L131),
[engine.py#L717-L861](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/engine/engine.py#L717-L861),
and [config.py#L16-L82](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/engine/config.py#L16-L82).

### Problem solved

A static expert cache can starve long-context KV/state; a static KV reservation
can leave VRAM idle during short-context decode. Move bytes between currencies
at an idle safe point.

### Dreamflash applicability

**Essential on 12 GiB.** ds4_discrete_config.h is a useful initial formula,
but context, KV bytes/token, graph scratch, display reserve, fragmentation,
and pinned staging must be runtime inputs. Fail with a budget explanation
rather than OOM during unrelated work.

### Required AMD/ROCm equivalent

Query hipMemGetInfo before and after dense weights, KV/state, and graph scratch.
Reserve configurable WDDM/display margin. At an idle safe point:

1. Stop new requests and drain CPU, transfer, and compute events.
2. Destroy HIP Graphs and release graph-owned allocations.
3. Resize expert slots, KV pages, and linear state pools from host source data.
4. Rebuild stable buffers and recapture graphs if enabled.
5. Publish capacities and resume scheduling.

Do not rely on hipMallocManaged as a substitute for a discrete VRAM cache.

### Expected benefit and latency model

~~~text
M_free  = M_total - M_dense - M_KV - M_state - M_graph - M_scratch - M_reserve
M_cache = floor(M_free / bytes_per_expert_slot) * bytes_per_expert_slot
C_V     = floor(M_cache / bytes_per_expert_slot)
dGain/dx ≈ (dH_V/dC_V)(S/B_P) - (dT_KV_capacity/dx)T_recompute_KV
~~~

The marginal expression is a heuristic. Preserve a hard minimum KV/state
capacity before extra expert slots.

### Difficulty

**High.** Safe draining, allocator fragmentation, graph-owned memory, and
state/KV address stability make this an operational subsystem.

### Dreamflash C++/Python API

Extend ds4_discrete_budget_t with state_bytes, graph_bytes,
allocator_margin_bytes, expert_slot_bytes, expert_slots, and kv_pages. Add:

~~~cpp
struct RuntimeResizeRequest {
    size_t kv_bytes;
    size_t state_bytes;
    uint32_t expert_slots;
};

bool dreamflash_rebuild_runtime(const RuntimeResizeRequest&, RuntimeIdleToken);
~~~

Engine.resize_runtime_cache returns measured new budget and graph mode. A
resize while a batch is active is rejected rather than partially applied.

### Benchmark required

Run contexts 512/2K/8K/32K/100K where feasible, sweep expert slots, resize
between short and long requests, and record VRAM free bytes, fragmentation,
hit rate, KV correctness, rebuild latency, and graph recapture time. Test failed
allocations and interrupted cleanup.

## 13. Semantic cache and checkpoint ideas

### FreeToken mechanism and source

This is separate from the exact MoE weight cache. FreeToken stores semantic
anchors at tool-call/reasoning boundaries, keeps a hybrid radix cache for full
attention KV plus recurrent/GDN state, and restores the deepest live checkpoint
after a prompt edit. LinearStatePool owns ping-pong state slots; the cache
manager donates/locks state rather than copying it unnecessarily.

Source: [scheduler/cache.py#L134-L169](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/scheduler/cache.py#L134-L169),
[scheduler/cache.py#L334-L428](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/scheduler/cache.py#L334-L428),
[hybrid_radix_cache.py#L1-L189](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/kvcache/hybrid_radix_cache.py#L1-L189),
[linear_state_pool.py#L32-L146](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/kvcache/linear_state_pool.py#L32-L146),
and [scheduler/prefill.py#L65-L189](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/scheduler/prefill.py#L65-L189).

### Problem solved

Long prompts, edits, and tool-call continuations otherwise recompute the
entire prefix and recurrent state. KV tokens alone are insufficient for a
recurrent/linear-attention state; snapshots must match exact token boundaries
and model epoch.

### Dreamflash applicability

**Useful after exact execution and memory rebuild.** It ports without
CUDA-specific policy, but is a correctness feature. It must not be mixed with
approximate expert caching or lossy cold-expert dropping.

### Required AMD/ROCm equivalent

- Keep checkpoint metadata and radix/page tables in host memory; keep live state
  tensors in a stable HIP state pool.
- Snapshot state with D2D hipMemcpyAsync into ping-pong slots, or use a host
  snapshot only if measured copy and memory budget justify it. Publish only
  after a completion event.
- Store token_pos, anchor kind, KV root/page table, state-slot generation,
  model/checkpoint fingerprint, and checksum/version.
- On restore, wait for the state event, switch handles, and invalidate all
  descendants after an edit. Rebuild graphs if addresses are not stable.

### Expected benefit and latency model

~~~text
T_recompute ≈ Δ(T_attention + T_MoE + T_state_update)
T_restore   ≈ state_bytes/B_D2D + page_table_update + graph_or_plan_update
net_saving  = T_recompute - T_restore
~~~

Checkpointing is useful only when net_saving is positive and its storage cost
does not lower total throughput more than recomputation.

### Difficulty

**High.** State correctness, COW/locking, parser-confirmed anchors, and
interaction with elastic memory are more important than copy speed.

### Dreamflash C++/Python API

~~~cpp
enum class AnchorKind { Turn, ToolCall, ReasoningBoundary, Chunk };

struct SemanticCheckpoint {
    uint64_t token_pos;
    AnchorKind kind;
    uint64_t state_slot;
    uint64_t state_generation;
    uint64_t kv_root;
    uint64_t model_fingerprint;
};

bool snapshot_checkpoint(const LiveState&, SemanticCheckpoint*, hipStream_t);
bool restore_checkpoint(const SemanticCheckpoint&, LiveState*, hipStream_t);
void invalidate_descendants(uint64_t token_pos);
~~~

CacheManager calls these methods only at parser-confirmed anchors. A failed
restore falls back to recomputation with a visible telemetry event.

### Benchmark required

Use repeated-turn, tool-call, reasoning, and mid-prompt-edit workloads. Compare
recompute and restore latency/memory, verify exact hidden-state/KV agreement,
test LRU eviction and COW/locking, and test fingerprint mismatch.

## 14. Runtime telemetry used by the scheduler

### FreeToken mechanism and source

FreeToken exposes per-layer hybrid CPU/GPU counts, cache misses, raw routing
statistics, working-set size, entropy, and experts-needed-for-90-percent.
benchbw.py measures CPU memory, PCIe, production gather, CPU MoE, and contended
overlap bandwidth. bench_profile.py stores a GPU/format-keyed recommendation
and derives hybrid fetch fraction from overlap data when available.

Source: [offload_cache.py#L806-L924](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/offload_cache.py#L806-L924),
[benchbw.py#L172-L241](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/benchbw.py#L172-L241),
[benchbw.py#L404-L583](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/benchbw.py#L404-L583),
and [bench_profile.py#L68-L139](https://github.com/FlashML-org/FreeToken/blob/184a4f114d00b7805274841488f2906233b5a961/python/freetoken/moe/bench_profile.py#L68-L139).

### Problem solved

Cache size, q*, prefetch depth, and CPU thread count vary by device, format,
batch, context, and workload. Without telemetry, placeholders become permanent
facts.

### Dreamflash applicability

**Required from the first benchmark build.** The current Dreamflash README
already calls for VRAM/RAM/SSD/PCIe probes and per-expert telemetry. Extend
that to one profile format consumed by the runtime.

### Required AMD/ROCm equivalent

Collect without synchronizing once per expert:

- route count, distinct count, entropy, working-set size, and reuse distance;
- VRAM hit, host-RAM hit, SSD miss, prefetch hit, waste, and bytes;
- H2D/D2H bytes and HIP event durations for transfer and compute;
- CPU task queue wait, CPU GEMV time, worker utilization, and thread count;
- storage queue depth, read latency, short reads, and pin/register failures;
- capacity, generations, evictions, active-eviction attempts, rebuild and graph
  epochs;
- q chosen, q predicted, q best in offline replay, and exposed hybrid time.

Use device counters plus one asynchronous copy to host or a lock-free host ring.
Use hipEventRecord for stage timings and Windows QPC for CPU/I/O timings.
ROCm profiling tools are optional diagnostics, not runtime dependencies on
Windows.

### Expected benefit and latency model

For profile key (gfx, ROCm, quant, batch, mode), maintain an EMA:

~~~text
B_hat = (1-α) B_old + α(bytes/elapsed)
J(q) = max(T_G(q), T_C(m-q), T_P(q))
       + λ_cpu CPU_load(q) + λ_stall queue_wait(q)
q_next = argmin J(q) over q* and neighboring integers
T_observed = T_runtime + T_counters + T_copyback + T_logging
~~~

Sample per batch or periodically, not per expert.

### Difficulty

**Medium.** Counters are easy; low-overhead correlation and profile invalidation
are the real work.

### Dreamflash C++/Python API

Use a versioned JSON profile consumed online:

~~~json
{
  "schema": 1,
  "device": "AMD Radeon RX 7700 XT",
  "arch": "gfx1101",
  "runtime": "ROCm 7.1",
  "format": "q2_k",
  "batch": 1,
  "pcie_gbs_overlap": 0.0,
  "cpu_gbs_overlap": 0.0,
  "storage_gbs": 0.0,
  "recommended_fetch_fraction": 0.0,
  "cache_slots": 0,
  "sample_count": 0,
  "profile_epoch": 0
}
~~~

The zeros are intentional placeholders; no NVIDIA number is copied. Add C++
TelemetrySink methods for bounded counters and a Python TelemetryProvider for
status/JSON export.

### Benchmark required

Measure overhead with counters off, batch sampling, and per-token sampling.
Compare predicted q* and cache hit rate with the best fixed policy on held-out
traces. Invalidate profiles when GPU name, gfx, ROCm version, quant format, CPU
thread count, or bank layout changes.

---

## Cross-subsystem implementation contract

### Dataflow

~~~text
FTW1 on NVMe
    │ Win32 overlapped read / aligned block
    ▼
canonical host bank (source of truth)
    ├── CPU executor: AVX2/Scalar dequant + GEMV
    └── HIP-pinned staging → H2D transfer stream → stable GPU slot arena
                                                │
                                                ▼
                                  HIP compute / rocWMMA / custom HIP GEMM
~~~

The scheduler sees one logical expert ID and receives a completion handle. The
source tier and physical slot are implementation details. A generation number
travels with every request to prevent an old SSD/H2D completion from committing
into a reused slot.

### Minimum C++ components

1. Ftw1Reader and HostExpertPool — exact aligned storage and host source.
2. HipRuntime — device/stream/event/graph capability probe and error wrapper.
3. HipSlotArena — stable bank arenas and generation-aware copies.
4. ExpertResidency — global logical/physical maps, LRU, active protection.
5. CpuExpertExecutor — persistent AVX2 workers and HIP ordering callbacks.
6. HybridPlanner — q* calculation and fixed-shape route/copy descriptors.
7. AsyncExpertScheduler — storage, pinned staging, H2D, and compute overlap.
8. RuntimeBudget — KV/state/cache sizing and idle safe-point rebuild.
9. TelemetrySink — counters and versioned profile export.

### Python engine surface

The Python layer should own configuration and scheduling policy, not device
memory lifetime:

~~~python
engine = DreamflashEngine(
    device="hip:0",
    weight_format="q2_k",
    ftw1_path="model.ftw1",
    moe_backend="hybrid",
    moe_cache_auto=True,
    moe_prefill_overlap="auto",
    graph_mode="auto",
)

engine.profile()
engine.telemetry_snapshot()
engine.resize_runtime_cache(...)
~~~

If the current engine uses PyTorch's HIP backend, isolate backend-specific
access behind dreamflash._hip_runtime; do not use torch.cuda names as the
architecture. A pure C++/HIP runner should remain possible for the decode loop.

### Capability probes before enabling features

At startup record:

- hipGetDeviceProperties: name, gcnArchName, VRAM, async engines, and
  concurrent-kernel support;
- hipHostMalloc, hipHostRegister, and hipHostGetDevicePointer behavior;
- async H2D bandwidth from pageable, allocated-pinned, and registered memory;
- HIP Graph capture/replay for kernel, memcpy, and host nodes;
- hipBLASLt/rocBLAS/rocWMMA availability for the selected format;
- CPU ISA (AVX2, FMA, AVX512/BF16 if available);
- Win32 unbuffered and overlapped I/O behavior for the actual NVMe volume.

Every feature has a safe fallback: explicit copies, eager launches, CPU
execution, pageable host source with pinned staging, or buffered I/O. The
fallback must be visible in runtime status and telemetry.

## Acceptance gates

The port is ready to be called functional only when all of the following are
true on the target machine:

1. FTW1 opens, rejects malformed data, and supplies byte-identical blocks to
   CPU and GPU paths.
2. The host bank fits within the explicit 16 GiB RAM budget, with bounded
   pinned staging and no uncontrolled paging.
3. Global GPU slot lookup/remap/copy passes adversarial traces without stale
   generation or active-eviction errors.
4. CPU and GPU expert outputs agree within documented quantization tolerance;
   CPU-only inference works when HIP is disabled.
5. Eager async scheduling overlaps measured independent stages; graph mode is
   an equality-tested optimization with a fallback.
6. q* selected from target overlap measurements is no worse than the best fixed
   integer q within benchmark tolerance.
7. Runtime cache/KV/state resize is idle-only, leak-free, and graph-safe.
8. Semantic checkpoint restore either matches anchor state exactly or falls back
   to recomputation.
9. Every throughput result includes routing trace, quant format, cache size,
   host residency, q, batch, context, and profile epoch.

## Bottom line

FreeToken contributes a coherent scheduler architecture, not a drop-in AMD
backend. The important Dreamflash choices are to preserve the canonical host
bank, make the GPU cache global and disposable, use explicit HIP DMA with
bounded pinned staging, and make CPU execution a peer branch of the same exact
route. q*, full-layer buffering, graphs, elastic allocation, semantic
checkpoints, and telemetry then become composable optimizations around that
stable core.

For the RX 7700 XT, the first performance target is not a copied NVIDIA tok/s
claim. It is a measured pipeline in which host-RAM hits, H2D copies, CPU expert
work, GPU expert work, and KV/state capacity are visible and independently
tunable. That is the condition under which FreeToken ideas can be trusted on
AMD/ROCm.
