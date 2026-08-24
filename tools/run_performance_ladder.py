"""Run and summarize Dreamflash's real-engine performance ladder."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

DEFAULT_ENGINE = Path(r"C:\Users\zacha\BigMoeOnEdge\build-hip\bin\bmoe-cli.exe")
DEFAULT_MODEL = Path(
    r"D:\repos\Dreamflash\models\DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf"
)
DEFAULT_CACHE_MB = 1500
DEFAULT_N_GPU_LAYERS = 44
DEFAULT_IO_THREADS = 4
DEFAULT_DENSE_WEIGHTS = "mmap"

DEFAULT_PROMPT = (
    "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15. "
    "Continue the sequence carefully, then explain why the pattern is deterministic."
)


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    stage: str
    label: str
    tokens: int
    cache_mb: int = DEFAULT_CACHE_MB
    ngram_k: int | None = None
    prefetch_layers: int | None = None
    overlap: bool = False


@dataclass(frozen=True)
class HarnessConfig:
    engine: Path
    model: Path
    repo_root: Path
    prompt: str = DEFAULT_PROMPT
    context: int = 512
    threads: int = 8
    ubatch: int = 128
    n_gpu_layers: int = DEFAULT_N_GPU_LAYERS
    io_threads: int = DEFAULT_IO_THREADS
    dense_weights: str = DEFAULT_DENSE_WEIGHTS
    ngram_min_match: int = 1
    timeout_seconds: float = 900.0
    window_seconds: float = 1.0
    python: str = sys.executable
    evaluator: Path = field(
        default_factory=lambda: Path(__file__).resolve().with_name("evaluate_raw_benchmarks.py")
    )


@dataclass(frozen=True)
class RunArtifacts:
    run_dir: Path
    stdout: Path
    stderr: Path
    metrics: Path
    route: Path
    io: Path
    evaluation: Path
    windows: Path
    manifest: Path
    evaluator_stdout: Path
    evaluator_stderr: Path

    def as_dict(self) -> dict[str, str]:
        return {key: str(value) for key, value in asdict(self).items()}


@dataclass(frozen=True)
class ProcessResult:
    returncode: int | None
    timed_out: bool
    elapsed_s: float
    error: str | None = None


def build_default_ladder(cache_mb: int = DEFAULT_CACHE_MB) -> tuple[RunSpec, ...]:
    """Return the fixed 11-run ladder requested by the performance mission."""

    specs = [
        RunSpec("gate2-ar-32", "gate2", "AR baseline", 32, cache_mb=cache_mb),
        RunSpec("gate3-ar-128", "gate3", "AR baseline", 128, cache_mb=cache_mb),
    ]
    specs.extend(
        RunSpec(f"spec1-ngram-k{k}", "spec1-ngram", f"N-gram K={k}", 128, cache_mb=cache_mb, ngram_k=k)
        for k in (2, 3, 4)
    )
    specs.extend(
        RunSpec(f"spec2-cache-{budget}mb", "spec2-cache", f"Cache {budget} MiB", 128, cache_mb=budget)
        for budget in (1500, 3000, 4500)
    )
    specs.extend(
        RunSpec(
            f"spec3-prefetch-{layers}",
            "spec3-prefetch-overlap",
            f"Prefetch {layers} + overlap",
            128,
            cache_mb=cache_mb,
            prefetch_layers=layers,
            overlap=True,
        )
        for layers in (1, 2, 3)
    )
    return tuple(specs)


def make_artifacts(run_dir: Path, spec: RunSpec) -> RunArtifacts:
    del spec
    run_dir.mkdir(parents=True, exist_ok=True)
    return RunArtifacts(
        run_dir=run_dir,
        stdout=run_dir / "stdout.txt",
        stderr=run_dir / "stderr.txt",
        metrics=run_dir / "metrics.csv",
        route=run_dir / "route.csv",
        io=run_dir / "io.csv",
        evaluation=run_dir / "evaluation.json",
        windows=run_dir / "windows.csv",
        manifest=run_dir / "run.json",
        evaluator_stdout=run_dir / "evaluator.stdout.txt",
        evaluator_stderr=run_dir / "evaluator.stderr.txt",
    )


def build_engine_command(spec: RunSpec, config: HarnessConfig, artifacts: RunArtifacts) -> list[str]:
    command = [
        str(config.engine),
        "--model",
        str(config.model),
        "--prompt",
        config.prompt,
        "--n-predict",
        str(spec.tokens),
        "--ctx-size",
        str(config.context),
        "--threads",
        str(config.threads),
        "--ubatch",
        str(min(config.ubatch, config.context)),
        "--n-gpu-layers",
        str(config.n_gpu_layers),
        "--moe-stream",
        "--cache-mb",
        str(spec.cache_mb),
        "--io-threads",
        str(config.io_threads),
        "--dense-weights",
        config.dense_weights,
        "--no-think",
        "--temp",
        "0",
        "--seed",
        "1",
        "--progress",
        "--csv",
        str(artifacts.metrics),
        "--route-trace",
        str(artifacts.route),
        "--io-trace",
        str(artifacts.io),
    ]
    if spec.ngram_k is not None:
        command.extend(
            [
                "--ngram",
                "--ngram-min-match",
                str(config.ngram_min_match),
                "--draft",
                str(spec.ngram_k),
            ]
        )
    if spec.prefetch_layers is not None:
        command.extend(["--prefetch", str(spec.prefetch_layers)])
    if spec.overlap:
        command.append("--overlap")
    return command


def _process_environment(config: HarnessConfig) -> dict[str, str]:
    environment = os.environ.copy()
    search_paths = [
        str(config.engine.resolve().parent),
        r"C:\Program Files\AMD\ROCm\7.1\bin",
        r"C:\Users\zacha\BigMoeOnEdge\build-hip\bin",
        environment.get("PATH", ""),
    ]
    environment["PATH"] = os.pathsep.join(dict.fromkeys(path for path in search_paths if path))
    return environment


def _execute(command: Sequence[str], stdout_path: Path, stderr_path: Path, config: HarnessConfig) -> ProcessResult:
    started = time.perf_counter()
    try:
        with stdout_path.open("w", encoding="utf-8", newline="") as stdout, stderr_path.open(
            "w", encoding="utf-8", newline=""
        ) as stderr:
            completed = subprocess.run(
                list(command),
                cwd=config.repo_root,
                env=_process_environment(config),
                stdout=stdout,
                stderr=stderr,
                timeout=config.timeout_seconds,
                check=False,
            )
    except subprocess.TimeoutExpired:
        with stderr_path.open("a", encoding="utf-8") as stderr:
            stderr.write(f"[runner] timed out after {config.timeout_seconds:.1f} seconds\n")
        return ProcessResult(None, True, time.perf_counter() - started)
    except OSError as exc:
        stderr_path.write_text(f"[runner] could not start process: {exc}\n", encoding="utf-8")
        return ProcessResult(None, False, time.perf_counter() - started, str(exc))
    return ProcessResult(completed.returncode, False, time.perf_counter() - started)


def _ensure_capture_files(artifacts: RunArtifacts) -> None:
    placeholders = {
        artifacts.metrics: "# performance ladder: engine did not produce metrics\n",
        artifacts.route: "# performance ladder: engine did not produce route trace\n",
        artifacts.io: "# performance ladder: engine did not produce I/O trace\n",
    }
    for path, placeholder in placeholders.items():
        if not path.exists():
            path.write_text(placeholder, encoding="utf-8")
    for path in (artifacts.stdout, artifacts.stderr):
        path.touch(exist_ok=True)


def _load_json(path: Path) -> dict[str, object] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _evaluate_run(config: HarnessConfig, artifacts: RunArtifacts) -> ProcessResult:
    command = [
        config.python,
        str(config.evaluator),
        "--metrics",
        str(artifacts.metrics),
        "--route",
        str(artifacts.route),
        "--io",
        str(artifacts.io),
        "--window-seconds",
        str(config.window_seconds),
        "--output",
        str(artifacts.evaluation),
        "--windows-output",
        str(artifacts.windows),
    ]
    return _execute(command, artifacts.evaluator_stdout, artifacts.evaluator_stderr, config)


def _write_manifest(
    spec: RunSpec,
    config: HarnessConfig,
    artifacts: RunArtifacts,
    command: Sequence[str],
    engine_result: ProcessResult,
    evaluator_result: ProcessResult,
) -> None:
    payload = {
        "schema_version": 1,
        "spec": asdict(spec),
        "command": list(command),
        "engine": asdict(engine_result),
        "evaluator": asdict(evaluator_result),
        "files": artifacts.as_dict(),
        "settings": {
            "prompt": config.prompt,
            "context": config.context,
            "threads": config.threads,
            "ubatch": min(config.ubatch, config.context),
            "n_gpu_layers": config.n_gpu_layers,
            "io_threads": config.io_threads,
            "dense_weights": config.dense_weights,
            "ngram_min_match": config.ngram_min_match,
            "window_seconds": config.window_seconds,
        },
    }
    artifacts.manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_one(
    spec: RunSpec, config: HarnessConfig, output_root: Path
) -> tuple[RunSpec, dict[str, object], int | None, bool, RunArtifacts, ProcessResult]:
    artifacts = make_artifacts(output_root / spec.run_id, spec)
    command = build_engine_command(spec, config, artifacts)
    engine_result = _execute(command, artifacts.stdout, artifacts.stderr, config)
    _ensure_capture_files(artifacts)
    evaluator_result = _evaluate_run(config, artifacts)
    report = _load_json(artifacts.evaluation)
    if report is None:
        report = {
            "schema_version": 1,
            "status": "evaluation_error",
            "warnings": ["evaluate_raw_benchmarks.py did not produce valid JSON"],
        }
    _write_manifest(spec, config, artifacts, command, engine_result, evaluator_result)
    return spec, report, engine_result.returncode, engine_result.timed_out, artifacts, evaluator_result


def _throughput_value(report: Mapping[str, object], key: str) -> object:
    throughput = report.get("throughput")
    if not isinstance(throughput, Mapping):
        return None
    return throughput.get(key)


def build_consolidated_summary(
    records: Iterable[Sequence[object]],
) -> dict[str, object]:
    runs: list[dict[str, object]] = []
    for record in records:
        spec = cast(RunSpec, record[0])
        report = cast(dict[str, object], record[1])
        returncode = cast(int | None, record[2])
        timed_out = cast(bool, record[3])
        extra = record[4:]
        if timed_out:
            status = "timeout"
        elif returncode != 0:
            status = "engine_failed"
        elif report.get("status") != "ok":
            status = "evaluation_incomplete"
        else:
            status = "ok"
        entry: dict[str, object] = {
            "run_id": spec.run_id,
            "stage": spec.stage,
            "label": spec.label,
            "tokens": spec.tokens,
            "cache_mb": spec.cache_mb,
            "ngram_k": spec.ngram_k,
            "prefetch_layers": spec.prefetch_layers,
            "overlap": spec.overlap,
            "status": status,
            "engine_returncode": returncode,
            "report": report,
            "throughput": report.get("throughput"),
        }
        if extra:
            artifacts = extra[0]
            if isinstance(artifacts, RunArtifacts):
                entry["artifacts"] = artifacts.as_dict()
            if len(extra) > 1 and isinstance(extra[1], ProcessResult):
                entry["evaluator_returncode"] = extra[1].returncode
        runs.append(entry)
    return {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(),
        "run_count": len(runs),
        "ok_count": sum(run["status"] == "ok" for run in runs),
        "runs": runs,
    }


def _format_metric(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def render_markdown_summary(summary: Mapping[str, object]) -> str:
    lines = [
        "# Dreamflash performance ladder",
        "",
        f"Runs: {summary.get('run_count', 0)}; OK: {summary.get('ok_count', 0)}",
        "",
        "| Run | Stage | Config | Status | accepted tok/s | P>=30 | P>=40 | p1 | p50 | p90 | p95 | p99 | worst |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    runs = summary.get("runs", [])
    for run in runs if isinstance(runs, list) else []:
        report = run.get("report", {}) if isinstance(run, Mapping) else {}
        throughput = report.get("throughput") if isinstance(report, Mapping) else None
        throughput = throughput if isinstance(throughput, Mapping) else {}
        worst = throughput.get("worst_window")
        worst_rate = worst.get("tokens_per_second") if isinstance(worst, Mapping) else None
        lines.append(
            "| {run} | {stage} | {label} | {status} | {accepted} | {p30} | {p40} | {p1} | {p50} | {p90} | {p95} | {p99} | {worst} |".format(
                run=run.get("run_id", "—"),
                stage=run.get("stage", "—"),
                label=run.get("label", "—"),
                status=run.get("status", "—"),
                accepted=_format_metric(throughput.get("accepted_tok_s")),
                p30=_format_metric(throughput.get("p_ge_30")),
                p40=_format_metric(throughput.get("p_ge_40")),
                p1=_format_metric(throughput.get("p1")),
                p50=_format_metric(throughput.get("p50")),
                p90=_format_metric(throughput.get("p90")),
                p95=_format_metric(throughput.get("p95")),
                p99=_format_metric(throughput.get("p99")),
                worst=_format_metric(worst_rate),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _default_output_dir(repo_root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    base = repo_root / "results" / "performance_ladder"
    candidate = base / stamp
    suffix = 1
    while candidate.exists():
        candidate = base / f"{stamp}-{suffix}"
        suffix += 1
    return candidate


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--evaluator", type=Path, default=Path(__file__).resolve().with_name("evaluate_raw_benchmarks.py"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ubatch", type=int, default=128)
    parser.add_argument("--n-gpu-layers", "-ngl", dest="n_gpu_layers", type=int, default=DEFAULT_N_GPU_LAYERS)
    parser.add_argument("--io-threads", type=int, default=DEFAULT_IO_THREADS)
    parser.add_argument("--dense-weights", choices=("mmap", "warm", "anon"), default=DEFAULT_DENSE_WEIGHTS)
    parser.add_argument("--ngram-min-match", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--only", action="append", metavar="RUN_ID", help="run only this ladder ID; repeatable")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the matrix and commands without launching the engine")
    parser.add_argument("--list", action="store_true", help="list the default ladder IDs and exit")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    ladder = build_default_ladder()
    if args.list:
        for spec in ladder:
            print(f"{spec.run_id}\t{spec.stage}\t{spec.label}\t{spec.tokens} tokens")
        return 0

    selected = ladder
    if args.only:
        wanted = set(args.only)
        known = {spec.run_id for spec in ladder}
        unknown = sorted(wanted - known)
        if unknown:
            print(f"unknown run ID(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        selected = tuple(spec for spec in ladder if spec.run_id in wanted)

    output_root = args.output_dir or _default_output_dir(Path(__file__).resolve().parent.parent)
    config = HarnessConfig(
        engine=args.engine,
        model=args.model,
        repo_root=Path(__file__).resolve().parent.parent,
        prompt=args.prompt,
        context=args.context,
        threads=args.threads,
        ubatch=args.ubatch,
        n_gpu_layers=args.n_gpu_layers,
        io_threads=args.io_threads,
        dense_weights=args.dense_weights,
        ngram_min_match=args.ngram_min_match,
        timeout_seconds=args.timeout_seconds,
        window_seconds=args.window_seconds,
        evaluator=args.evaluator,
    )

    if not args.dry_run:
        missing = [str(path) for path in (config.engine, config.model, config.evaluator) if not path.is_file()]
        if missing:
            print("missing required path(s):", file=sys.stderr)
            print("\n".join(missing), file=sys.stderr)
            return 2

    output_root.mkdir(parents=True, exist_ok=True)
    records: list[tuple[RunSpec, dict[str, object], int | None, bool, RunArtifacts, ProcessResult]] = []
    for spec in selected:
        artifacts = make_artifacts(output_root / spec.run_id, spec)
        command = build_engine_command(spec, config, artifacts)
        if args.dry_run:
            print(f"[{spec.run_id}] {' '.join(command)}")
            continue
        print(f"[{spec.run_id}] running {spec.label} ({spec.tokens} tokens)", flush=True)
        result = run_one(spec, config, output_root)
        records.append(result)
        _, report, returncode, timed_out, run_artifacts, _evaluator_result = result
        status = "timeout" if timed_out else "ok" if returncode == 0 and report.get("status") == "ok" else "failed"
        print(f"[{spec.run_id}] {status}; artifacts: {run_artifacts.run_dir}", flush=True)
        if args.stop_on_error and status != "ok":
            break

    if args.dry_run:
        return 0

    summary = build_consolidated_summary(records)
    summary["output_dir"] = str(output_root)
    summary["requested_run_ids"] = [spec.run_id for spec in selected]
    summary_json = output_root / "summary.json"
    summary_markdown = output_root / "summary.md"
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary_markdown.write_text(render_markdown_summary(summary), encoding="utf-8")
    print(f"summary JSON: {summary_json}")
    print(f"summary Markdown: {summary_markdown}")
    return 0 if summary["ok_count"] == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
