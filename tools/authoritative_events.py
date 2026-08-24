"""Convert BMOE target-only progress output into verifier event JSONL.

The adapter accepts only per-token ``BMOE_PROGRESS`` records. It does not
invent timestamps, interpolate missing tokens, or convert speculative drafts
into accepted output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

WORKLOADS = (
    "chat",
    "prose",
    "code",
    "math",
    "json",
    "tool_call",
    "long_context",
    "random_topic",
)


def parse_progress(path: Path, workload: str) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    elapsed_s = 0.0
    expected_step = 1

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not raw_line.startswith("BMOE_PROGRESS "):
            continue
        try:
            payload = json.loads(raw_line.removeprefix("BMOE_PROGRESS "))
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number}: malformed BMOE_PROGRESS JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"line {line_number}: progress payload is not an object")

        step = payload.get("step")
        wall_ms = payload.get("wall_ms")
        if not isinstance(step, int) or step != expected_step:
            raise ValueError(f"line {line_number}: expected progress step {expected_step}, got {step!r}")
        if isinstance(wall_ms, bool) or not isinstance(wall_ms, (int, float)) or wall_ms <= 0:
            raise ValueError(f"line {line_number}: wall_ms must be a positive number")

        elapsed_s += float(wall_ms) / 1000.0
        events.append(
            {
                "workload": workload,
                "timestamp_s": elapsed_s,
                "accepted": 1,
                "drafted": 0,
                "rejected": 0,
                "step": step,
                "wall_ms": wall_ms,
                "read_mb": payload.get("read_mb"),
                "cache_hit_pct": payload.get("cache_hit_pct"),
                "evidence_kind": "external_target_only_progress",
            }
        )
        expected_step += 1

    if not events:
        raise ValueError("no BMOE_PROGRESS records found; refusing to create events")
    return events


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    events = parse_progress(args.progress, args.workload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for event in events:
            handle.write(json.dumps(event, separators=(",", ":")) + "\n")
    print(f"converted {len(events)} target-only progress events")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
