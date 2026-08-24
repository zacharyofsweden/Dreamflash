# Speculation telemetry gap

Audit date: 2026-08-24. Read-only inspection of BigMoeOnEdge at commit
`d2664a7c1395cae82780d701a946f3c89b7e62f1` and the Dreamflash harness.

## Verdict

| Question | Finding |
|---|---|
| Per-token accepted/user-visible timestamps under speculation | **No engine-supplied timestamp exists.** Accepted tokens are delivered to the callback in order, but `BMOE_PROGRESS.wall_ms` is decode-group cost, not an emission timestamp; later tokens in the group receive `wall_ms=0`. |
| Reconstruct drafted/rejected tokens | **Aggregate counts only.** Per turn, `rejected_draft_count = mtp_drafted - mtp_accepted` is inferable (subject to an un-emitted EOG token), but pass boundaries, draft identities, rejected identities, and acceptance times are not reconstructible. |
| `verify_40tps.py --mode events` for speculative runs | **Invalid with current output.** The adapter requires positive `wall_ms`, while speculative group rows after the first are zero-cost accounting rows; its derived time would also be decode time, not user-visible emission time. |
| `tools/authoritative_events.py` scope | **Keep target-only.** Its `accepted=1,drafted=0,rejected=0` mapping is truthful only for a non-speculative target token stream. Do not infer speculative events in this adapter. |

## Real evidence from source and artifacts

### What BigMoeOnEdge emits today

- `--progress` emits exactly these per-token JSON fields:
  `step`, `steps`, `wall_ms`, `io_ms`, `compute_ms`, `mgmt_ms`, `stall_ms`,
  `read_mb`, `cache_hit_pct`, `majflt`, `cpu_ms`, `dense_resident_frac`, optional
  `reset`, `delta_reasoning`, and `delta_text`.
  Source: `BigMoeOnEdge/cli/main.cpp:93-109`; contract:
  `BigMoeOnEdge/docs/telemetry.md:6-87`.
- The generation loop drafts `n_draft`, increments `mtp_drafted`, counts the
  matching prefix as `n_acc`, increments `mtp_accepted`, increments
  `mtp_decodes` once per verify decode, and increments `drafted_steps` only when
  `n_draft > 0`: `BigMoeOnEdge/core/src/engine/session.cpp:1205-1299` and
  `1300-1367`.
- The loop emits one `TokenMetrics` per confirmed output token. For a grouped
  decode, `wall_ms`, `loop_overhead_ms`, `mtp_draft_ms`, I/O, fault, and CPU cost
  are written only on the first confirmed row; subsequent rows receive zeros:
  `BigMoeOnEdge/core/src/engine/session.cpp:1369-1426` and
  `BigMoeOnEdge/core/include/bmoe/metrics.h:90-100`.
- A local `token_gaps_ms` list is used only to calculate summary percentiles;
  the individual gap/timestamp is never placed in `TokenMetrics`, CSV, or
  `BMOE_PROGRESS`: `BigMoeOnEdge/core/src/engine/session.cpp:1388-1393` and
  `1471-1490`.
- The per-token CSV contains `turn`, `wall_ms`, `loop_overhead_ms`,
  `mtp_batch`, and `mtp_draft_ms`, but no timestamp, token role, draft count,
  accepted-draft count, rejected-draft count, or token ID. Header source:
  `BigMoeOnEdge/core/src/metrics/csv_metrics_sink.cpp:54-66,104-112`.
- Session `BMOE_DONE` exposes these speculation fields exactly:
  `mtp_drafted`, `mtp_accepted`, `mtp_decodes`, `mtp_draft_s_tok`,
  `drafted_steps`, and `loop_overhead_s_tok`; it has no source name, pass ID,
  draft/reject list, or per-token time. Emitter:
  `BigMoeOnEdge/cli/main.cpp:329-342`; documented at
  `BigMoeOnEdge/docs/telemetry.md:439-464`.
- `RunSummary` also has `mtp_draft_read_mib`, but the current `BMOE_DONE` and
  CSV summary do not emit it: `BigMoeOnEdge/core/include/bmoe/metrics.h:208-235`
  and `BigMoeOnEdge/core/src/metrics/csv_metrics_sink.cpp:71-97`.

### What the Dreamflash verifier consumes

- `tools/authoritative_events.py` reads only `BMOE_PROGRESS`, requires sequential
  `step` and strictly positive `wall_ms`, cumulatively sums `wall_ms` into
  `timestamp_s`, and hard-codes `accepted=1`, `drafted=0`, `rejected=0`:
  [source](../tools/authoritative_events.py#L26-L67).
- `verify_40tps.py` events mode validates and buckets only `workload` and
  `timestamp_s`; the `accepted`, `drafted`, and `rejected` fields are currently
  ignored: [source](../tools/verify_40tps.py#L203-L258).
- Dreamflash DFlash2 is currently a truth/simulation path, not a live BMOE event
  source. Its own code labels the acceptance profile as reference accounting,
  not DeepSeek-V4 measurement, and the proposal metrics say
  `reference/synthetic accounting; no live drafter execution`:
  `tools/speculative_decoding/dflash2_truth.py:26-28` and
  `tools/verify_40tps.py:488-503`.

## Source-level inference

1. **No per-token speculative acceptance timestamp is available.** The callback
   order proves which committed tokens were delivered, and `delta_text` carries
   the parsed text delta, but the only emitted timing is the decode bracket. A
   consumer can timestamp stdout arrival externally, but that is transport/UI
   arrival evidence, not an engine timestamp.
2. **`mtp_batch` is not a draft count.** It is `confirmed.size()`; it tells how
   many tokens were emitted by that decode. It cannot reveal how many proposals
   were tested and rejected. The exact rejected tail is deleted from KV at
   `session.cpp:1358-1366` and is not serialized.
3. **The aggregate subtraction is not a per-pass reconstruction.**
   `mtp_drafted - mtp_accepted` gives a turn-level rejected-tail count in normal
   completion. It cannot assign rejections to a pass or recover token IDs. The
   EOG branch increments `n_acc` before suppressing the EOG token from output, so
   `accepted_draft_count` and user-visible committed count must be separate.
4. **DFlash2 is not represented by the current BMOE telemetry contract.** BMOE
   has `DraftSource::{none,mtp,ngram,dflash}` (`config.h:224-231`), but its
   resolved CSV source maps only MTP and n-gram; BMOE `dflash` is recorded as
   `spec=off` (`session.cpp:771-786`). The one-shot summary similarly labels the
   non-MTP case as `ngram` (`cli/main.cpp:805-813`). Any DFlash/DFlash2 claim
   must therefore carry an explicit source/model identity sidecar until this is
   fixed.

## Instrumentation required before speculative events are authoritative

Use two records, because committed-token timing and speculative accounting have
different cardinalities.

### 1. One committed-token event per emitted token

Add a monotonic generation-relative `timestamp_s` captured at the engine emission
boundary (or define a wrapper-side stdout-arrival timestamp explicitly). Each
record should contain exactly:

`schema`, `workload`, `run_id`, `turn`, `pass_id`, `step`, `timestamp_s`,
`source`, `token_id`, `piece`, `token_role`, `committed`.

`token_role` must distinguish `target_anchor`, `accepted_draft`, and
`fallback_target`. The events file must contain only `committed=true` token
records, or `verify_40tps.py` must filter by that field; the current loader counts
every JSON object and would overcount a mixed pass trace.

### 2. One structured speculation-pass record per verify pass

Record these common fields:

`schema`, `workload`, `run_id`, `turn`, `pass_id`, `source`, `start_position`,
`configured_k`, `drafted_count`, `verified_draft_count`,
`accepted_draft_count`, `rejected_draft_count`, `committed_count`,
`accepted_prefix_len`, `draft_token_ids`, `target_prediction_ids` (or an
equivalent `matched_positions` vector), `target_kv_keep`, `next_position`,
`draft_ms`, `verify_ms`, `total_ms`, `loop_overhead_ms`.

These fields make rejected positions and their timing auditable rather than
inferable from totals. `drafted_count`, `verified_draft_count`, and
`accepted_draft_count` must remain distinct; for the current linear loop,
`rejected_draft_count = verified_draft_count - accepted_draft_count`.

### Phase 13–16 required fields

| Phase | Required additional fields |
|---|---|
| 13 — DFlash2 | `source=dflash2`, `target_model`, `draft_model`, `k`, `block_width`, `position_acceptance`, `mean/p50/p90_accepted_draft_tokens`, `mean_committed_tokens`, `mean_draft_wall_ms`, `mean_verify_wall_ms`, `mean_total_wall_ms`, `single_ar_wall_ms`, plus the common pass record. Keep `local_dspark_supported` and `qwen_dflash2_block8_supported` as capability flags, not performance evidence. |
| 14 — MTP | `source=mtp`, `mtp_p_min`, per-position draft confidence if adaptive drafting is enabled, `mtp_drafted`, `mtp_accepted`, `mtp_decodes`, `drafted_steps`, `mtp_draft_s_tok`, and `mtp_draft_read_mib`, plus the common pass record. |
| 15 — N-Gram | `source=ngram`, `ngram_min_match`, `ngram_max_match`, `match_length`, `drafted_steps`, `abstained_steps`, `draft_ms`, and explicit zero `draft_read_mib`, plus the common pass record. |
| 16 — pass-level deduplication | `pass_id`, `k`, `raw_expert_accesses`, `unique_expert_transfers`, `avoided_expert_transfers`, `raw_bytes`, `transferred_bytes`, `avoided_bytes`, `deduplication_fraction`, and the actual `(layer,expert)` key set or a trace reference that can reproduce it. Label `physical_transfer_ledger_valid` as modelled accounting unless a PCIe/NVMe trace is also present. |

The existing verifier field names are a useful compatibility baseline:
`accepted_draft_tokens`, `verified_draft_tokens`, `unique_target_experts`,
`extra_ssd_experts`, `extra_ssd_bytes`, `draft_wall_seconds`,
`verify_wall_seconds`, `matched_positions`, `committed_tokens`,
`rejected_tokens`, `target_kv_keep`, `next_position`, and the dedup ledger names
`raw_expert_accesses`, `unique_expert_transfers`, `avoided_expert_transfers`,
`raw_bytes`, `transferred_bytes`, `avoided_bytes`.

Until these records exist, use `authoritative_events.py` only with `spec=off`
target-only progress and keep Phase 13–16 results explicitly labelled as
reference/synthetic or modelled accounting.
