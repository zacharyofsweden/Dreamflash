# Authoritative target-only run

Run date: 2026-08-24. The model file was not modified.

## Result

No token was emitted. The run was bounded at 180 seconds and stopped after the
GGUF loader, context construction, graph reservation, warm-up decode, and
expert-streaming initialization had completed, but before the first
`BMOE_PROGRESS` record. This is a post-warm-up timeout, not a completed
generation and not a throughput measurement.

The wrapper exit code was `124` (wall-time termination). The child
`bmoe-cli.exe` exit code reported by the wrapper was `-1` after termination.

## Model and engine

- Model: `D:\repos\Dreamflash\models\DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf`
- Exact model size: `57,337,555,712` bytes (`53.3997600079 GiB`; loader metadata prints `53.39 GiB`)
- Loader metadata: GGUF V3, 60 key-value pairs, 1,328 tensors, `deepseek4`, 43 layers, 160 experts, default top-k 6
- Engine: `C:\Users\zacha\BigMoeOnEdge\build-hip\bin\bmoe-cli.exe`
- Engine version: `0.19.0`
- ROCm path used: `C:\Program Files\AMD\ROCm\7.1\bin`
- Device: AMD Radeon RX 7700 XT, gfx1101, 12,272 MiB VRAM

The command used one requested token, prompt `OK`, `temp=0`, context `64`,
ubatch `8`, two compute threads, one I/O thread, `--moe-stream`, a 1,500 MiB
expert cache, progress output, CSV metrics, route tracing, and I/O tracing:

```text
bmoe-cli.exe -m D:\repos\Dreamflash\models\DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf -p OK -n 1 -c 64 -t 2 --ubatch 8 --no-think --temp 0 --seed 1 --moe-stream --cache-mb 1500 --io-threads 1 --progress --csv results\authoritative_target_run_metrics.csv --route-trace results\authoritative_target_run_route.csv --io-trace results\authoritative_target_run_io.csv
```

The command did not pass `--dflash`, `--mtp`, `--ngram`, `--draft`,
`--drop-cold-experts`, or `--n-expert-used`. Speculation was therefore not
requested; no speculative token was emitted.

## Observed metrics

| field | value |
|---|---:|
| requested tokens | 1 |
| emitted tokens | 0 |
| token `wall_ms` | unavailable; no progress record |
| process wall time | 181,466.844 ms, including termination overhead |
| wall-time bound | 180 s |
| read bytes | 1,829,081,088, summed from the partial I/O trace |
| progress `read_mb` | unavailable |
| progress `cache_hit_pct` | unavailable |
| route residency hits | 0 / 258 observed rows |
| route rows | 258 |
| I/O rows | 729 |
| I/O speculative rows | 0 / 729 |

The route trace contains phase `0` only, and the I/O trace is partial. These
values are evidence of work performed before timeout; they are not a token
latency or throughput claim.

## Loader and runtime notes

The loader accepted the model metadata and reported `MXFP4 MoE`, a 54,676.27
MiB CPU-mapped model buffer, a constructed context, and a completed warm-up
decode. The engine then reported expert streaming enabled with 160 experts,
`o_direct=1`, one I/O thread, and a 1,500 MiB cache.

Non-fatal runtime notes in stderr:

- Flash Attention was not supported and was disabled.
- The requested context `64` resolved internally to `n_ctx=256`; ubatch remained `8` and batch was `64`.
- There was no fatal model-loader error. Termination was caused by the external wall-time bound before token telemetry was emitted.

## Artifacts and validation

- [stdout](../results/authoritative_target_run_stdout.txt): 0 bytes; no `BMOE_PROGRESS` records.
- [stderr](../results/authoritative_target_run_stderr.txt): 214,474 bytes; contains loader, scheduler, warm-up, and streaming diagnostics.
- [metrics CSV](../results/authoritative_target_run_metrics.csv): 0 bytes because no token completed.
- [route CSV](../results/authoritative_target_run_route.csv): 258 parsed data rows.
- [I/O CSV](../results/authoritative_target_run_io.csv): 729 parsed data rows; all have `spec=0`.
- [events JSONL](../results/authoritative_target_run_events.jsonl): empty; no synthetic token event was created without a progress record.
- [run JSON](../results/authoritative_target_run.json): structured record of the command, exit statuses, loader state, metrics, and validation.

The raw artifacts and the run JSON were validated for existence, byte counts,
CSV parsing, row counts, and the absence of progress/event records.

## Follow-up B: completed untraced target-only token

The launcher was then run against the same exact D: model without diagnostic
tracing. This completed one target-only token and is the first real throughput
measurement for the complete requested GGUF. It is still a one-token probe, not
a stability gate.

| field | value |
|---|---:|
| requested/emitted tokens | 1 / 1 |
| engine progress `wall_ms` | 54,978.5 ms |
| engine summary `s/token` | 55.111 s/token |
| effective/raw decode rate | 0.018 tok/s |
| model load | 163.420 s |
| prompt prefill | 257.502 s for 17 tokens |
| time to first token | 420.922 s |
| read volume | 1,352.29 MiB (1,352.29 MiB/token) |
| cache hit rate | 4.4% |
| compute / cache management / flash I/O | 41.129 / 0.044 / 13.939 s/token |
| cache evictions / re-reads | 2,382 / 698 |
| speculation | off; MTP, n-gram, DFlash, draft, expert drop, and expert-count override absent |

The stdout progress record was converted into exactly one
`external_target_only_progress` event. The generated text was `Rem`; that
output and the timing are evidence of execution only, not a quality claim.
The raw run files are under `results/real_runs/` locally and are intentionally
ignored because they are machine-local logs.

The separate Windows physical sampler
(`results/authoritative_decode_live_telemetry.json`) collected 180 one-second
samples during the first three minutes of this run. It observed real process
CPU, committed memory, VRAM, and physical-disk counters, but its bounded window
ended before the token completed. It therefore supports loader/pre-token
resource evidence only; it is not a complete physical telemetry capture of the
55-second decode interval. GPU utilization, PCIe H2D, and cache counters were
unavailable and remain null.

The engine stderr also records `load_tensors: offloaded 0/44 layers to GPU` and
`expert streaming ...` on the CPU path. The GPU device was detected, but this
baseline did not request dense-layer offload. The separate GPU audit records two
non-lossy offload probes that both failed before the first token, so 0.018 tok/s
is neither an optimized hardware ceiling nor evidence for a 40 tok/s gate.
