"""Evaluate BMOE metrics, route, and I/O CSV traces without synthetic data."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

DECIMAL_GB = 1_000_000_000
MIB = 1024 * 1024
WINDOW_SECONDS = 1.0
THRESHOLDS = (30.0, 40.0)
EPSILON = 1e-12


@dataclass(frozen=True)
class TokenPoint:
    step: int
    turn: int
    wall_ms: float
    completed_s: float


@dataclass(frozen=True)
class MetricsTrace:
    metadata: dict[str, str]
    summary: dict[str, str]
    tokens: tuple[TokenPoint, ...]
    read_bytes: int
    cache_hit_pct: tuple[float, ...]

    @property
    def token_count(self) -> int:
        return len(self.tokens)


@dataclass(frozen=True)
class RollingWindow:
    index: int
    start_s: float
    end_s: float
    token_count: int
    tokens_per_second: float


@dataclass(frozen=True)
class CsvTable:
    metadata: dict[str, str]
    summary: dict[str, str]
    rows: tuple[dict[str, str], ...]


def _parse_number(value: object, field: str, row_number: int, integer: bool = False) -> float | int:
    if value is None or value == "":
        raise ValueError(f"row {row_number}: missing {field}")
    try:
        parsed = float(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"row {row_number}: {field} must be numeric") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"row {row_number}: {field} must be finite")
    if integer:
        if not parsed.is_integer():
            raise ValueError(f"row {row_number}: {field} must be an integer")
        return int(parsed)
    return parsed


def _parse_key_values(line: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for token in line.split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if key:
            values[key] = value
    return values


def read_csv_table(path: Path) -> CsvTable:
    metadata: dict[str, str] = {}
    summary: dict[str, str] = {}
    header: list[str] | None = None
    rows: list[dict[str, str]] = []

    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                comment = line[1:].strip()
                if comment.startswith("summary "):
                    summary.update(_parse_key_values(comment[8:]))
                else:
                    metadata.update(_parse_key_values(comment))
                continue
            fields = next(csv.reader([line]))
            if header is None:
                header = [field.strip() for field in fields]
                if not header or any(not field for field in header):
                    raise ValueError(f"{path}:{line_number}: invalid CSV header")
                continue
            if len(fields) != len(header):
                raise ValueError(
                    f"{path}:{line_number}: expected {len(header)} columns, got {len(fields)}"
                )
            rows.append(dict(zip(header, fields)))

    return CsvTable(metadata, summary, tuple(rows))


def load_metrics(source: Path | Iterable[Mapping[str, object]]) -> MetricsTrace:
    if isinstance(source, (str, Path)):
        table = read_csv_table(Path(source))
        rows: Iterable[Mapping[str, object]] = table.rows
        metadata, summary = table.metadata, table.summary
    else:
        rows = source
        metadata, summary = {}, {}

    elapsed_s = 0.0
    tokens: list[TokenPoint] = []
    cache_hit_pct: list[float] = []
    read_bytes = 0
    for row_number, row in enumerate(rows, start=1):
        step = int(_parse_number(row.get("step", row_number), "step", row_number, integer=True))
        turn = int(_parse_number(row.get("turn", 0), "turn", row_number, integer=True))
        wall_ms = float(_parse_number(row.get("wall_ms", 0), "wall_ms", row_number))
        if wall_ms < 0:
            raise ValueError(f"row {row_number}: wall_ms must be non-negative")
        elapsed_s += wall_ms / 1000.0
        tokens.append(TokenPoint(step, turn, wall_ms, elapsed_s))

        if row.get("cache_hit_pct") not in (None, ""):
            cache_pct = float(_parse_number(row["cache_hit_pct"], "cache_hit_pct", row_number))
            if cache_pct >= 0:
                cache_hit_pct.append(cache_pct)
        if row.get("read_bytes") not in (None, ""):
            read_bytes += int(_parse_number(row["read_bytes"], "read_bytes", row_number, integer=True))

    return MetricsTrace(metadata, summary, tuple(tokens), read_bytes, tuple(cache_hit_pct))


def rolling_windows(tokens: Sequence[TokenPoint], window_seconds: float = WINDOW_SECONDS) -> list[RollingWindow]:
    """Return one exact one-second window ending at every token completion.

    A window is ``(end - window_seconds, end]``. This is an event-anchored rolling
    window, so grouped speculative rows at the same completion time count as
    separate committed tokens without inventing intermediate timestamps.
    """

    if window_seconds <= 0 or not math.isfinite(window_seconds):
        raise ValueError("window_seconds must be finite and positive")
    windows: list[RollingWindow] = []
    first_in_window = 0
    for index, token in enumerate(tokens):
        start_s = token.completed_s - window_seconds
        while first_in_window <= index and tokens[first_in_window].completed_s <= start_s + EPSILON:
            first_in_window += 1
        count = index - first_in_window + 1
        windows.append(RollingWindow(index, start_s, token.completed_s, count, count / window_seconds))
    return windows


def percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("cannot calculate a percentile of no values")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction)


def _accepted_tok_s(trace: MetricsTrace) -> float | None:
    reported = trace.summary.get("eff_tps")
    if reported not in (None, ""):
        try:
            value = float(reported)
        except ValueError:
            value = math.nan
        if math.isfinite(value) and value >= 0:
            return value
    if trace.tokens and trace.tokens[-1].completed_s > 0:
        return trace.token_count / trace.tokens[-1].completed_s
    return None


def _summarize_throughput(trace: MetricsTrace, windows: Sequence[RollingWindow], window_seconds: float) -> dict[str, object]:
    rates = [window.tokens_per_second for window in windows]
    worst_window = min(windows, key=lambda window: (window.tokens_per_second, window.index))
    probabilities = {
        str(int(threshold)): {
            "threshold_tok_s": threshold,
            "passing_windows": sum(rate >= threshold for rate in rates),
            "window_count": len(rates),
            "probability": sum(rate >= threshold for rate in rates) / len(rates),
        }
        for threshold in THRESHOLDS
    }
    return {
        "window_seconds": window_seconds,
        "window_semantics": "event-anchored rolling (end-window, end] windows; one per token completion",
        "rolling_window_count": len(windows),
        "token_count": trace.token_count,
        "decode_duration_s": trace.tokens[-1].completed_s,
        "overall_tok_s": trace.token_count / trace.tokens[-1].completed_s
        if trace.tokens[-1].completed_s > 0
        else None,
        "accepted_tokens": trace.token_count,
        "accepted_tok_s": _accepted_tok_s(trace),
        "mean_tok_s": sum(rates) / len(rates),
        "p1": percentile(rates, 0.01),
        "p50": percentile(rates, 0.50),
        "p90": percentile(rates, 0.90),
        "p95": percentile(rates, 0.95),
        "p99": percentile(rates, 0.99),
        "min": min(rates),
        "max": max(rates),
        "p_ge_30": probabilities["30"]["probability"],
        "p_ge_40": probabilities["40"]["probability"],
        "worst_window": asdict(worst_window),
        "probabilities": probabilities,
    }


def _summarize_cache(trace: MetricsTrace, route: CsvTable | None) -> dict[str, object]:
    result: dict[str, object] = {
        "metrics_reported_final_pct": trace.cache_hit_pct[-1] if trace.cache_hit_pct else None,
        "metrics_reported_final_rate": trace.cache_hit_pct[-1] / 100.0 if trace.cache_hit_pct else None,
        "metrics_reported_mean_pct": sum(trace.cache_hit_pct) / len(trace.cache_hit_pct)
        if trace.cache_hit_pct
        else None,
        "metrics_reported_samples": len(trace.cache_hit_pct),
    }
    if route is None:
        result.update({"route_rows": 0, "route_residency_hit_rate": None, "route_residency_hit_rate_excluding_dropped": None})
        return result

    rows = route.rows
    hits = sum(int(_parse_number(row.get("residency", 0), "residency", i, integer=True)) != 0 for i, row in enumerate(rows, 1))
    dropped = sum(int(_parse_number(row.get("dropped", 0), "dropped", i, integer=True)) != 0 for i, row in enumerate(rows, 1))
    eligible = len(rows) - dropped
    eligible_hits = sum(
        int(_parse_number(row.get("residency", 0), "residency", i, integer=True)) != 0
        and int(_parse_number(row.get("dropped", 0), "dropped", i, integer=True)) == 0
        for i, row in enumerate(rows, 1)
    )
    result.update(
        {
            "route_rows": len(rows),
            "route_residency_hits": hits,
            "route_dropped_rows": dropped,
            "route_residency_hit_rate": hits / len(rows) if rows else None,
            "route_residency_hit_rate_excluding_dropped": eligible_hits / eligible if eligible else None,
        }
    )
    return result


def _summarize_route(route: CsvTable) -> dict[str, object]:
    rows = route.rows
    keys = {
        (
            row.get("turn", "0"),
            row.get("phase", "0"),
            row.get("step", "0"),
            row.get("layer", "0"),
            row.get("expert", "0"),
        )
        for row in rows
    }
    payload = sum(
        int(_parse_number(row.get("expert_bytes", 0), "expert_bytes", i, integer=True))
        for i, row in enumerate(rows, 1)
    )
    return {
        "row_count": len(rows),
        "unique_route_keys": len(keys),
        "expert_payload_bytes": payload,
        "expert_payload_gb": payload / DECIMAL_GB,
        "metadata": route.metadata,
    }


def _summarize_io(io_trace: CsvTable) -> dict[str, object]:
    requested = 0
    read = 0
    spec_requested = 0
    spec_read = 0
    latency_ns = 0
    for i, row in enumerate(io_trace.rows, 1):
        req_bytes = int(_parse_number(row.get("req_bytes", 0), "req_bytes", i, integer=True))
        read_bytes = int(_parse_number(row.get("read_bytes", 0), "read_bytes", i, integer=True))
        spec = int(_parse_number(row.get("spec", 0), "spec", i, integer=True))
        requested += req_bytes
        read += read_bytes
        latency_ns += int(_parse_number(row.get("latency_ns", 0), "latency_ns", i, integer=True))
        if spec:
            spec_requested += req_bytes
            spec_read += read_bytes
    return {
        "row_count": len(io_trace.rows),
        "requested_bytes": requested,
        "requested_gb": requested / DECIMAL_GB,
        "read_bytes": read,
        "read_gb": read / DECIMAL_GB,
        "read_mib": read / MIB,
        "spec_requested_bytes": spec_requested,
        "spec_read_bytes": spec_read,
        "demand_requested_bytes": requested - spec_requested,
        "demand_read_bytes": read - spec_read,
        "latency_ns_sum": latency_ns,
        "metadata": io_trace.metadata,
    }


def _file_metadata(*tables: CsvTable | None) -> tuple[dict[str, str], list[str]]:
    metadata: dict[str, str] = {}
    warnings: list[str] = []
    models = set()
    for table in tables:
        if table is None:
            continue
        model = table.metadata.get("model")
        if model:
            models.add(model)
        for key, value in table.metadata.items():
            metadata.setdefault(key, value)
    if len(models) > 1:
        warnings.append(f"CSV model metadata disagree: {sorted(models)}")
    return metadata, warnings


def evaluate_run(
    metrics_path: Path,
    route_path: Path | None = None,
    io_path: Path | None = None,
    window_seconds: float = WINDOW_SECONDS,
) -> dict[str, object]:
    metrics_table = read_csv_table(metrics_path)
    trace = load_metrics(metrics_table.rows)
    trace = MetricsTrace(trace.metadata, metrics_table.summary, trace.tokens, trace.read_bytes, trace.cache_hit_pct)
    route = read_csv_table(route_path) if route_path else None
    io_trace = read_csv_table(io_path) if io_path else None
    metadata, warnings = _file_metadata(metrics_table, route, io_trace)

    result: dict[str, object] = {
        "schema_version": 1,
        "status": "ok" if trace.tokens else "insufficient_evidence",
        "files": {
            "metrics": str(metrics_path),
            "route": str(route_path) if route_path else None,
            "io": str(io_path) if io_path else None,
        },
        "metadata": metadata,
        "metrics_summary": metrics_table.summary,
        "metrics": {
            "token_count": trace.token_count,
            "read_bytes": trace.read_bytes,
            "read_gb": trace.read_bytes / DECIMAL_GB,
            "read_mib": trace.read_bytes / MIB,
            "decode_duration_s": trace.tokens[-1].completed_s if trace.tokens else None,
        },
        "throughput": None,
        "cache": _summarize_cache(trace, route),
        "route": _summarize_route(route) if route else None,
        "io": _summarize_io(io_trace) if io_trace else None,
        "warnings": warnings,
    }
    if trace.tokens:
        windows = rolling_windows(trace.tokens, window_seconds)
        result["throughput"] = _summarize_throughput(trace, windows, window_seconds)
    else:
        warnings.append("no per-token metric rows; throughput gates are unavailable")
    if route_path is None:
        warnings.append("route CSV not provided; route residency cache rate is unavailable")
    if io_path is None:
        warnings.append("I/O CSV not provided; physical I/O volume is unavailable")
    return result


def write_window_csv(path: Path, windows: Sequence[RollingWindow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(windows[0])) if windows else ["index", "start_s", "end_s", "token_count", "tokens_per_second"])
        writer.writeheader()
        writer.writerows(asdict(window) for window in windows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True, help="raw bmoe_metrics CSV")
    parser.add_argument("--route", type=Path, help="raw route_trace CSV")
    parser.add_argument("--io", type=Path, help="raw io_trace CSV")
    parser.add_argument("--window-seconds", type=float, default=WINDOW_SECONDS)
    parser.add_argument("--output", type=Path, help="write the JSON report here")
    parser.add_argument("--windows-output", type=Path, help="write the exact rolling windows as CSV")
    args = parser.parse_args()

    result = evaluate_run(args.metrics, args.route, args.io, args.window_seconds)
    if args.windows_output and result["throughput"] is not None:
        trace = load_metrics(args.metrics)
        write_window_csv(args.windows_output, rolling_windows(trace.tokens, args.window_seconds))
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
