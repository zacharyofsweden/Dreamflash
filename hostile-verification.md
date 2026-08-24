# Hostile Verification Harness

## Goal
Build and run an auditable 3,600-window stability harness that separates measured evidence from replay assumptions, verifies speculation and pass-level deduplication, and reports measured-input roofline ceilings for 50/60/75 tok/s.

## Tasks

- [x] Define test-first contracts for adjacent one-second windows, exact gate denominators, speculation coverage, and report schema → Verify: focused tests failed before implementation and pass after it.
- [x] Implement `tools/verify_40tps.py` with eight workloads, replay/event input modes, strict window validation, 30/40 gates, and 50/60 exploration → Verify: focused tests plus a full CLI run.
- [x] Implement DFlash2 K=2/3/4/5/6/8, isolated MTP/N-Gram comparisons, and pass-level transfer ledgers → Verify: every requested K and positive avoided-byte accounting are present.
- [x] Implement `tools/verify_40tps.ps1` as a safe Windows entry point → Verify: parser validation and a full replay run.
- [x] Add measured SSD-backed roofline calculations for 50/60/75 tok/s with assumptions explicitly labeled → Verify: numeric ceiling invariants and report entries.
- [x] Run validation, the full 3,600-window harness, and generate `results/VERIFIED_BENCHMARK_RESULTS.json` plus `docs/VERIFIED_STABILITY_REPORT.md` → Verify: output paths exist, JSON parses, and report cites the actual run mode and limitations.

## Done When

- [x] The harness enforces exactly adjacent `[n, n+1)` windows and records all 3,600 windows.
- [x] All eight requested workloads and all requested speculation modes are represented in the result JSON.
- [x] No replay result is presented as physical hardware proof when the model/engine is unavailable or the source is synthetic.
- [x] Fresh validation output is available for the changed Python and PowerShell artifacts.
