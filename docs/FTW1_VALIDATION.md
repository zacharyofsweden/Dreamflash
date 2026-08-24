# DREAMFLASH-FTW1 Layout Validation

Phase 12 was measured on 2026-08-24 against the real DeepSeek GGUF on the target NVMe volume:

```text
source: C:\Users\zacha\dreamflash\models\DeepSeek-V4-Flash-80G-imatrix-0731.gguf
source bytes: 70,864,186,112
geometry: 43 layers × 160 experts
storage: Kingston NVMe SNVS500G, C:\ (NTFS)
```

The raw QD report is [`results/hardware/ftw1_qd_phase12.json`](../results/hardware/ftw1_qd_phase12.json). The source-to-FTW1 hash comparison is [`results/hardware/ftw1_fidelity_phase12.json`](../results/hardware/ftw1_fidelity_phase12.json).

## Fixture and fidelity

The benchmark selected 32 real experts (four layers × eight experts) so that the FTW1 excerpt remained small enough to create in the temporary workspace. The selected source ranges were copied without dequantization or re-encoding.

| property | standard GGUF | FTW1 excerpt |
|---|---:|---:|
| file bytes | 70,864,186,112 | 289,984,512 |
| physical requests for 32 experts | 96 tensor ranges | 32 expert blocks |
| direct bytes per iteration | 289,800,192 | 289,538,048 |
| alignment | source ranges rounded to 4 KiB | 4 KiB block offset and length |

Every one of the 96 source tensor ranges matched the corresponding FTW1 tensor payload by SHA-256: **96/96 matches, byte-for-byte fidelity true**. This validates the selected benchmark slice, not an unperformed full-model conversion of all 6,880 expert groups.

## Windows Direct I/O verification

`benchmark_ftw1_qd.exe` opens both files with:

```cpp
FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED
```

The benchmark allocates 4 KiB-aligned buffers, requires aligned offsets and lengths, gives every overlapped request its own event, and waits with `GetOverlappedResult`. Before each layout run it submits an offset-1 control read. The control read is rejected with `ERROR_INVALID_PARAMETER`, proving that the active handle enforces unbuffered alignment.

All 10 records in the raw report have:

```text
direct_io = true
overlapped = true
alignment_probe_rejected = true
```

## NVMe QD results

Queue depth is the maximum number of physical read requests submitted before completion collection. The latency percentiles are per-QD-batch completion times. Throughput below is decimal MB/s; the raw executable field is MiB/s and was converted by 1.048576 for this table. CPU is process CPU utilization during the run, shown as `GGUF / FTW1`.

| QD | GGUF p50 / p95 / p99 (µs) | GGUF MB/s | FTW1 p50 / p95 / p99 (µs) | FTW1 MB/s | throughput gain | CPU % G/F |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,510.5 / 3,105.4 / 3,193.5 | 1,556.7 | 4,698.3 / 5,156.0 / 5,450.0 | 1,944.8 | 1.25× | 2.10 / 1.05 |
| 4 | 6,836.3 / 8,449.7 / 8,531.6 | 1,700.0 | 18,251.9 / 19,270.9 / 20,295.0 | 1,983.4 | 1.17× | 7.33 / 5.35 |
| 8 | 13,865.7 / 15,541.1 / 15,658.7 | 1,725.0 | 35,856.4 / 38,134.1 / 38,641.6 | 1,992.5 | 1.16× | 3.26 / 3.23 |
| 16 | 28,213.5 / 29,184.6 / 29,710.8 | 1,733.3 | 72,351.6 / 72,823.4 / 73,520.0 | 2,009.4 | 1.16× | 4.21 / 2.71 |
| 32 | 54,831.2 / 56,772.7 / 57,182.9 | 1,744.9 | 143,648.0 / 144,455.9 / 144,455.9 | 2,015.6 | 1.16× | 3.76 / 5.44 |

### Interpretation

FTW1 improves whole-workload throughput by 16–25% across QD1–QD32. Its per-batch latency is larger at the same nominal QD because one FTW1 request is a roughly 9 MB complete expert block, while a standard GGUF request is one of three smaller tensor ranges. Comparing those p50 values as if they were equal logical units would be misleading; throughput and total completion time for the same 32-expert workload are the fair layout comparison.

The layout-level win comes from request shape and metadata overhead, not from a lower raw NAND latency. The FTW1 run reads essentially the same logical bytes, but turns 96 scattered range requests into 32 aligned expert requests.

## Reproduction

Prepare a real-GGUF excerpt and aligned manifests:

```powershell
$benchRoot = Join-Path $env:TEMP 'dreamflash-phase12'
python tools/fast_weight_format/prepare_qd_benchmark.py `
  C:/Users/zacha/dreamflash/models/DeepSeek-V4-Flash-80G-imatrix-0731.gguf `
  "$benchRoot/selected.ftw1" "$benchRoot/manifest"
```

Build and run the native Windows benchmark:

```powershell
cmake --build build --config Debug --target benchmark_ftw1_qd
build/Debug/benchmark_ftw1_qd.exe `
  --gguf C:/Users/zacha/dreamflash/models/DeepSeek-V4-Flash-80G-imatrix-0731.gguf `
  --gguf-manifest "$benchRoot/manifest/gguf.tsv" `
  --ftw1 "$benchRoot/selected.ftw1" `
  --ftw1-manifest "$benchRoot/manifest/ftw1.tsv" `
  --iterations 20 --output results/hardware/ftw1_qd_phase12.json
```

The fixture-preparation command also writes `metadata.json`, including the per-tensor source and FTW1 SHA-256 values used for the fidelity result.

## Limitations

`FILE_FLAG_NO_BUFFERING` bypasses the Windows page cache; it does not flush or disable the NVMe controller’s internal cache. The QD benchmark therefore measures uncached OS reads with the device in its normal state. The test is a storage-layout benchmark over a real model excerpt, not an end-to-end inference benchmark or a claim about all 6,880 experts.
