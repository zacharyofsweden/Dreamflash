# Quality Shortcut Audit

The official verification path must execute every selected target expert and keep
authoritative target verification intact. The following existing convenience paths
are excluded from official performance claims:

| Location | Shortcut | Audit result |
| --- | --- | --- |
| `deepseek_v4_runner.py` | `--drop-cold-experts 0.85`, `--drop-in-prefill` | Lossy; excluded. |
| `run_clean_session_chat.py` | `--drop-cold-experts 0.95` | Lossy; excluded. |
| `benchmark_context_scaling.py` | `--drop-cold-experts 0.85` | Lossy; excluded. |
| `bmoe-cli` | `--n-expert-used N` | Changes routing width; excluded unless `0`/default is used. |
| `tools/verify_40tps.py` replay mode | Deterministic generated windows | Evidence only; never a hardware throughput claim. |
| `tools/benchmark_gpu_paths.hip` | GPU byte-touch kernel | Transfer/launch boundary only; not production quantized GEMV. |

`tools/run_authoritative_benchmark.ps1` is the target-only baseline launcher. Its
command intentionally omits all speculative flags, expert-dropping flags, and routing
width overrides. It emits a failure instead of producing event evidence when the engine
cannot load the model or does not emit one progress record per token.

The C: repository copy of the requested model is 2,642,411,520 bytes and the engine
rejects it because `blk.2.ffn_down_exps.weight` exceeds file bounds. A complete exact
copy is also present at `D:\repos\Dreamflash\models\...` with the manifest size
57,337,555,712 bytes; the authoritative launcher now prefers that path. The separate
70.86 GB, 160-expert model remains non-authoritative and cannot support the claim.
