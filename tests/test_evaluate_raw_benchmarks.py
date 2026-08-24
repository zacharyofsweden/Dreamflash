import csv
import sys
from pathlib import Path
from typing import cast

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "tools"))

from evaluate_raw_benchmarks import (
    evaluate_run,
    load_metrics,
    rolling_windows,
)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_grouped_metrics_share_decode_completion_and_count_each_token() -> None:
    rows = [
        {"step": "1", "wall_ms": "100", "mtp_batch": "2"},
        {"step": "2", "wall_ms": "0", "mtp_batch": "2"},
        {"step": "3", "wall_ms": "900", "mtp_batch": "1"},
    ]

    trace = load_metrics(rows)
    windows = rolling_windows(trace.tokens)

    assert trace.token_count == 3
    assert [token.completed_s for token in trace.tokens] == [0.1, 0.1, 1.0]
    assert [window.token_count for window in windows] == [1, 2, 3]


def test_evaluate_run_aggregates_route_cache_and_io_bytes(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.csv"
    route = tmp_path / "route.csv"
    io = tmp_path / "io.csv"
    write_csv(
        metrics,
        ["step", "wall_ms", "mtp_batch", "cache_hit_pct", "read_bytes"],
        [
            {"step": 1, "wall_ms": 100, "mtp_batch": 1, "cache_hit_pct": 0, "read_bytes": 100},
            {"step": 2, "wall_ms": 100, "mtp_batch": 1, "cache_hit_pct": 50, "read_bytes": 200},
        ],
    )
    write_csv(
        route,
        ["turn", "phase", "step", "layer", "expert", "residency", "dropped", "expert_bytes"],
        [
            {"turn": 0, "phase": 1, "step": 1, "layer": 0, "expert": 1, "residency": 1, "dropped": 0, "expert_bytes": 10},
            {"turn": 0, "phase": 1, "step": 1, "layer": 0, "expert": 2, "residency": 0, "dropped": 0, "expert_bytes": 10},
            {"turn": 0, "phase": 1, "step": 1, "layer": 0, "expert": 3, "residency": 0, "dropped": 1, "expert_bytes": 10},
        ],
    )
    write_csv(
        io,
        ["turn", "phase", "step", "layer", "expert", "proj", "lane", "spec", "req_bytes", "read_bytes", "latency_ns"],
        [
            {"turn": 0, "phase": 1, "step": 1, "layer": 0, "expert": 2, "proj": 0, "lane": 0, "spec": 0, "req_bytes": 100, "read_bytes": 120, "latency_ns": 10},
            {"turn": 0, "phase": 1, "step": 1, "layer": 0, "expert": 3, "proj": 0, "lane": 0, "spec": 1, "req_bytes": 100, "read_bytes": 180, "latency_ns": 20},
        ],
    )

    result = evaluate_run(metrics, route, io)
    throughput = cast(dict[str, object], result["throughput"])
    cache = cast(dict[str, object], result["cache"])
    io_summary = cast(dict[str, object], result["io"])

    assert result["status"] == "ok"
    assert throughput["rolling_window_count"] == 2
    assert throughput["p_ge_30"] == 0.0
    assert cache["route_residency_hit_rate"] == pytest.approx(1 / 3)
    assert io_summary["read_bytes"] == 300
    assert io_summary["spec_read_bytes"] == 180
    assert io_summary["requested_bytes"] == 200


def test_throughput_reports_accepted_rate_and_worst_window(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.csv"
    metrics.write_text(
        "# summary tokens=3 eff_tps=41.5\n"
        "step,wall_ms\n"
        "1,100\n"
        "2,0\n"
        "3,1000\n",
        encoding="utf-8",
    )

    result = evaluate_run(metrics)
    throughput = cast(dict[str, object], result["throughput"])
    worst_window = cast(dict[str, object], throughput["worst_window"])

    assert throughput["accepted_tok_s"] == pytest.approx(41.5)
    assert worst_window["tokens_per_second"] == 1.0
    assert throughput["p_ge_30"] == pytest.approx(0.0)
    assert throughput["p_ge_40"] == pytest.approx(0.0)


def test_empty_metrics_are_reported_as_insufficient_evidence(tmp_path: Path) -> None:
    metrics = tmp_path / "empty.metrics.csv"
    metrics.write_text("# bmoe_metrics v2\n", encoding="utf-8")

    result = evaluate_run(metrics)

    assert result["status"] == "insufficient_evidence"
    assert result["throughput"] is None
    warnings = cast(list[str], result["warnings"])
    assert any("no per-token metric rows" in warning for warning in warnings)
