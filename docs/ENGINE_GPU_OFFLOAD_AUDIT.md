# Engine GPU offload audit

Audit date: 2026-08-24. Scope is static source/docs review plus bounded authoritative-run
probes. No BigMoeOnEdge engine source was changed.

## Verdict

The authoritative 53.4 GiB GGUF is a `deepseek4` model with `n_layer_all = 43`, 160 experts,
and default top-k 6. The current authoritative launcher defaults to `GpuLayers = 0`, so its
target-only command is a CPU-dense baseline. The existing run log confirms `offloaded 0/44 layers
to GPU`.

For a first non-lossy GPU-placement probe, use:

```text
--moe-stream --n-gpu-layers 44 --dense-weights mmap
```

Keep greedy decoding and leave the quality-changing switches absent: do not add
`--n-expert-used`, `--drop-cold-experts`, `--route-ahead`, `--mtp`, `--ngram`, `--dflash`, or a
draft width. `--moe-stream` is the byte-identity path described by the engine docs; the offload
configuration itself has not yet been runtime-verified on this exact GGUF.

A bounded `-ngl 43` probe on the exact model did load 43/44 layers, completed warm-up, then
exited before the first token with `ROCm error: unspecified launch failure`. A follow-up
`-ngl 44 --dense-weights mmap` probe loaded 44/44 layers, completed warm-up, then exited
before the first token with Windows access violation `0xC0000005` (`-1073741819`). Neither
GPU placement has produced a valid token on this engine/model pair. The failures are recorded
in `results/authoritative_gpu_probe.json` and `results/authoritative_gpu44_mmap_probe.json`.

`-ngl 43` is accepted and compatible with `--moe-stream`, but it is not a full 43-block offload.
llama.cpp counts the output layer in its offload total and assigns layers from the tail:

| Setting | GPU placement for this 43-layer model | Log total |
| --- | --- | ---: |
| `-ngl 0` | no repeating layer and no output layer | `0/44` |
| `-ngl 43` | repeating layers 1–42 plus output; repeating layer 0 stays CPU | `43/44` |
| `-ngl 44` | repeating layers 0–42 plus output | `44/44` |
| `-ngl 99` | same placement as 44; the loader clamps the count | `44/44` |

Therefore `-ngl 43` is safe/meaningful as a partial placement, but `-ngl 44` is the exact
explicit value for all repeating layers plus the output. `-ngl 99` is also source-supported, but
44 makes the intended boundary auditable.

## Source-backed facts

- `cli/main.cpp:589-590` parses `-ngl`, `--n-gpu-layers`, and `--gpu-layers` into
  `RunConfig::n_gpu_layers`; `--moe-stream` is a separate flag.
- `core/src/engine/session.cpp:407-420` always loads with `use_mmap=true` and
  `use_extra_bufts=false`, passes the count to llama.cpp, and, for any positive count, installs
  the expert override pattern `.*exps.*|.*shexp.*` to `ggml_backend_cpu_buffer_type()`.
  This is a generic CPU-buffer override, not a literal `ROCm_Host` request. No extra `-ot` flag
  is needed for this bmoe-cli path.
- `third_party/llama.cpp/src/llama-model.cpp:1292-1317` computes the GPU start as
  `n_layer_all + 1 - n_gpu_layers`, assigns the repeating layers, and assigns the output layer
  at index `n_layer_all`. `:1601-1613` logs the output/repeating counts and the `N/44` total;
  `:1683-1686` maps negative counts to all `n_layer_all + 1` layers.
- `core/include/bmoe/config.h:30-110` makes `Anonymous` the default dense-weight mode.
  `core/src/moe/dense_weights.cpp:46-68,85-125` shows that Anonymous/Pinned mode copies every
  captured non-expert tensor and writes `d.tensor->data = buf`; it does not check whether the
  tensor's backing buffer is a GPU buffer. By contrast, Mmap/Warmed mode does not perform this
  data-pointer rebind (`:63-68`). This is a static compatibility hazard for GPU-resident dense
  tensors, not a runtime failure claimed by this audit.

`--dense-weights mmap` is consequently the conservative first placement probe: it leaves the
llama.cpp tensor allocation untouched and avoids an explicit dense-copy/warm pass. `warm` also
avoids the rebind, but it deliberately sweeps the dense file into the page cache and is a poor
first choice for a model much larger than host RAM. This is a recommendation from the code path,
not a completed hardware validation.

## Dreamflash launcher omissions

`tools/run_authoritative_benchmark.ps1` exposes `-GpuLayers`, but its default is `0` at line 14
and it appends `--n-gpu-layers` only when the value is positive at lines 93–95. The eight-workload
wrapper passes that same default through at `tools/verify_authoritative_suite.ps1:13,40`.
Consequently, the authoritative command omits:

1. `--n-gpu-layers 44` (or `-ngl 44`), so dense/repeating layers remain CPU-resident.
2. `--dense-weights mmap`, leaving the engine's `anon` default active if GPU offload is enabled
   later.

The launcher does not need to add a tensor-buffer override: BigMoeOnEdge installs the expert CPU
override internally whenever the GPU-layer count is positive. The launcher also correctly omits
the quality-changing expert-count/drop/speculation flags for the target-only baseline.

## Evidence boundaries

The exact model metadata and the CPU-only result are source/runtime evidence:

- `results/authoritative_target_run.json` records 57,337,555,712 bytes, 53.3997600079 GiB,
  `deepseek4`, 43 layers, 160 experts, and top-k 6.
- `docs/AUTHORITATIVE_TARGET_RUN.md:122-127` records `offloaded 0/44 layers to GPU` for the
  existing target-only run.

`BigMoeOnEdge/PERFORMANCE_AND_OPTIMIZATIONS.md:18-21,54,94-103` claims a `-ngl 99` dense-only
configuration and 44/44 offload, but the local historical artifacts do not form a matching proof:
the recorded `build-hip/bin/run_lldb.txt` arguments omit `-ngl`, its backtrace contains
`offloaded 0/44`, and `run_gpu_dense.csv` has no GPU-layer/offload field. Treat the historical
6,129.78 MiB and 1.53 s claims as unverified until a bounded run logs `44/44` on this exact
launcher/model pair.

This audit establishes the configuration, the missing launcher flags, and two failed runtime
probes; it does not establish GPU utilization, GPU throughput, or CPU/GPU numerical equivalence.
