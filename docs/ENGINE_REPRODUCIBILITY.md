# Engine reproducibility

Investigation date: 2026-08-24. No model file was modified and no cache was cleared.

## Verdict

Yes. A real local DeepSeek-V4 target-only greedy generation ran through the HIP build of
BigMoeOnEdge. The run used the complete local target GGUF, `temp=0`, one generated token,
and no draft/speculation source. It emitted real per-token, route, cache, and expert-I/O
artifacts. This is evidence of local target execution, not a claim of upstream golden-output
equivalence.

The packaged `ds4.exe` is a separate path and fails before generation because this model lacks
`deepseek4.vocab_size`; BMOE loads the same file successfully.

## Model files

| file | bytes | GGUF/range result |
|---|---:|---|
| `C:\Users\zacha\dreamflash\models\DeepSeek-V4-Flash-80G-imatrix-0731.gguf` | 70,864,186,112 (65.997 GiB) | v3, 1,328 tensors, 60 KVs; data offset 5,334,720; maximum tensor end exactly equals file size; 0 out-of-bounds tensors |
| `DSV4-Flash-DSpark-draft-bf16.gguf` | 10,896,056,800 | 81 tensors; all ranges valid |
| `DSV4-Flash-DSpark-draft-bf16-tl40.gguf` | 10,896,056,800 | 81 tensors; all ranges valid |
| `DSV4-Flash-DSpark-draft-Q8_0.gguf` | 3,424,649,216 | 81 declared tensors, 79 out of bounds; truncated fixture |
| `DSV4-Flash-DSpark-draft-Q8_0-tl40.gguf` | 3,424,649,216 | 81 declared tensors, 79 out of bounds; truncated fixture |

For the complete target, `blk.2.ffn_down_exps.weight` is `[2048,4096,160]`, Q4_K,
754,974,720 bytes at absolute offset 3,254,742,720, ending at 4,009,717,440. It is well
inside the file. For each Q8-labeled draft fixture, the same tensor is declared as MXFP4
`[2048,4096,256]`; its declared end exceeds the 3,424,649,216-byte file by 5,707,408,800
bytes.

The prior `results/traces/capture_attempt.json` error is real loader evidence, but names a
different, absent file: `DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf`.
Its reported error is:

```text
tensor 'blk.2.ffn_down_exps.weight' data is not within the file bounds, model is corrupted or incomplete
```

The 70.86-GB target is not the 86.72-GB filename in `tools/model_downloader.py`; that manifest
describes a different 256-expert-style artifact and explicitly performs only a size check, not
a checksum or tensor-range check. The current target is range-complete and was accepted by the
real loader.

## Real engines and launchers

- `C:\Users\zacha\dreamflash\ds4\ds4.exe` and companion `ds4-*` binaries are present. They
  need the existing ROCm 7.1 directory on `PATH`; `winport\run_ds4.sh` supplies that dependency
  path. With it, `ds4 --help` exits 0.
- `C:\Users\zacha\BigMoeOnEdge\build-hip\bin\bmoe-cli.exe` is the usable local engine for
  this check. `--version` reports `0.19.0`, `--list-archs` includes `deepseek4`, and the binary
  links the HIP/llama runtime in the adjacent `build-hip\bin` directory.
- `C:\Users\zacha\repos\Dreamflash\tools\run_authoritative_benchmark.ps1` defaults to the
  complete HIP BMOE binary when present and retains the requested repo REAP model path;
  that default correctly fails closed because the repo model is incomplete.
  `deepseek_v4_runner.py` and the session launchers enable n-gram/draft or other speculative
  options; they are not target-only baselines.
- The packaged DS4 binary was tested with the complete target and returned exit 1:
  `ds4: required metadata key is missing: deepseek4.vocab_size`. The smallest external artifact
  for that path is either a DS4-compatible GGUF carrying `deepseek4.vocab_size=129280` or a
  rebuilt DS4 binary using the current source fallback from `tokenizer.ggml.tokens`. Neither was
  created here.

## Bounded real target-only run

The process was given a 120-second wall-time bound. The exact engine argument vector was:

```text
C:\Users\zacha\BigMoeOnEdge\build-hip\bin\bmoe-cli.exe -m C:\Users\zacha\dreamflash\models\DeepSeek-V4-Flash-80G-imatrix-0731.gguf -p OK -n 1 -t 2 -c 64 --ubatch 8 --no-think --temp 0 --moe-stream --cache-mb 1500 --io-threads 1 --progress --csv C:\Users\zacha\repos\Dreamflash\results\engine_repro_bmoe_target_run2_metrics.csv --route-trace C:\Users\zacha\repos\Dreamflash\results\engine_repro_bmoe_target_run2_route.csv --io-trace C:\Users\zacha\repos\Dreamflash\results\engine_repro_bmoe_target_run2_io.csv
```

The process ran from `2026-08-24T11:32:21.956Z` to `2026-08-24T11:33:33.631Z` and exited 0.
The loader reported 60 KVs, 1,328 tensors, `deepseek4`, 160 experts, and top-k 6 on the RX
7700 XT. It generated one target token (`",\n`). The resolved CSV configuration says
`temp=0`, `spec=off`, `mtp_batch=1`, `mtp_drafted=0`, `mtp_accepted=0`, and `mtp_decodes=1`.

Raw evidence:

- [progress/stdout](../results/engine_repro_bmoe_target_run2_stdout.txt): one `BMOE_PROGRESS`
  record, `step=1`, `wall_ms=12981.3`, `read_mb=2228.13`, `cache_hit_pct=0.0`.
- [metrics](../results/engine_repro_bmoe_target_run2_metrics.csv): one per-token row and the
  resolved target-only configuration.
- [route trace](../results/engine_repro_bmoe_target_run2_route.csv): 516 rows = 43 layers ×
  6 experts × prefill/decode; all rows are cold-cache misses (`residency=0`).
- [I/O trace](../results/engine_repro_bmoe_target_run2_io.csv): 1,473 physical expert-read rows,
  with offsets, requested/read bytes, lanes, projection, and `latency_ns`; every row has
  `spec=0`.
- [derived target-token event](../results/engine_repro_bmoe_target_run2_events.jsonl): one
  `timestamp_s=12.9813` event with `accepted=1`, `drafted=0`, `rejected=0`.

The engine directly emits elapsed per-token `wall_ms`, cache counters, route rows, and I/O
latencies. The JSONL adapter derives a cumulative elapsed timestamp from `wall_ms`; it is not an
absolute wall-clock timestamp. Target-only `accepted=1` means the emitted target token was
confirmed by greedy decoding, not that a speculative draft was accepted. For actual speculative
accept/reject timing, the current interface exposes aggregate `mtp_drafted`/`mtp_accepted`
counters and `mtp_batch`, but no individual acceptance timestamps.

## Commands and exit statuses

| check | exit/status |
|---|---:|
| `python C:\Users\zacha\dreamflash\gguf_check.py` | 0 |
| `bmoe-cli --version` with HIP/ROCm DLL paths | 0 (`0.19.0`) |
| `bmoe-cli --list-archs` with HIP/ROCm DLL paths | 0 (`deepseek4` listed) |
| `ds4.exe --help` with `winport;ROCm 7.1` on `PATH` | 0 |
| `ds4.exe --inspect ...DeepSeek-V4-Flash-80G-imatrix-0731.gguf` | 1 (`deepseek4.vocab_size` missing) |
| malformed first BMOE attempt with a spaced prompt | 1 (`unknown arg: with`; harness mistake, no model load) |
| corrected bounded BMOE target-only run above | 0 |
| `authoritative_events.py` over the real BMOE progress file | 0 (`converted 1 target-only progress events`) |

The successful run is real engine evidence. Existing replay/simulation files under
`results/traces` and `VERIFIED_BENCHMARK_RESULTS.json` were not used as evidence for this verdict.
