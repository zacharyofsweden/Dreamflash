import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "tools"))

from run_performance_ladder import (
    HarnessConfig,
    _parse_args,
    _process_environment,
    build_consolidated_summary,
    build_default_ladder,
    build_engine_command,
    make_artifacts,
    render_markdown_summary,
)


def test_default_ladder_contains_requested_gates_and_feature_sweeps() -> None:
    ladder = build_default_ladder()

    assert len(ladder) == 11
    assert [(item.stage, item.tokens) for item in ladder[:2]] == [
        ("gate2", 32),
        ("gate3", 128),
    ]
    assert [item.ngram_k for item in ladder[2:5]] == [2, 3, 4]
    assert [item.cache_mb for item in ladder[5:8]] == [1500, 3000, 4500]
    assert [item.prefetch_layers for item in ladder[8:]] == [1, 2, 3]
    assert all(item.overlap for item in ladder[8:])


def test_engine_command_captures_all_required_traces_and_variant_flags(tmp_path: Path) -> None:
    config = HarnessConfig(
        engine=Path("engine.exe"),
        model=Path("model.gguf"),
        repo_root=tmp_path,
        prompt="repeat this",
    )
    spec = build_default_ladder()[2]
    artifacts = make_artifacts(tmp_path / spec.run_id, spec)

    command = build_engine_command(spec, config, artifacts)

    assert command[0] == "engine.exe"
    assert command[command.index("--n-gpu-layers") + 1] == "44"
    assert command[command.index("--csv") + 1] == str(artifacts.metrics)
    assert command[command.index("--route-trace") + 1] == str(artifacts.route)
    assert command[command.index("--io-trace") + 1] == str(artifacts.io)
    assert "--ngram" in command
    assert command[command.index("--draft") + 1] == "2"
    assert "--overlap" not in command


def test_harness_and_cli_default_to_gpu_offload_and_mmap(tmp_path: Path) -> None:
    config = HarnessConfig(engine=Path("engine.exe"), model=Path("model.gguf"), repo_root=tmp_path)
    args = _parse_args([])

    assert args.engine == Path(r"C:\Users\zacha\BigMoeOnEdge\build-hip\bin\bmoe-cli.exe")
    assert args.model == Path(
        r"D:\repos\Dreamflash\models\DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf"
    )
    assert config.n_gpu_layers == 44
    assert config.io_threads == 4
    assert config.dense_weights == "mmap"
    assert args.n_gpu_layers == 44
    assert args.io_threads == 4
    assert args.dense_weights == "mmap"
    assert _parse_args(["-ngl", "52"]).n_gpu_layers == 52


def test_gpu_gate_commands_use_authoritative_deterministic_ar_settings(tmp_path: Path) -> None:
    args = _parse_args([])
    config = HarnessConfig(
        engine=args.engine,
        model=args.model,
        repo_root=tmp_path,
        n_gpu_layers=args.n_gpu_layers,
        io_threads=args.io_threads,
        dense_weights=args.dense_weights,
    )

    for spec, token_count in zip(build_default_ladder()[:2], (32, 128)):
        artifacts = make_artifacts(tmp_path / spec.run_id, spec)
        command = build_engine_command(spec, config, artifacts)

        assert command[0] == r"C:\Users\zacha\BigMoeOnEdge\build-hip\bin\bmoe-cli.exe"
        assert command[command.index("--model") + 1] == (
            r"D:\repos\Dreamflash\models\DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf"
        )
        assert command[command.index("--n-predict") + 1] == str(token_count)
        assert command[command.index("--n-gpu-layers") + 1] == "44"
        assert command[command.index("--cache-mb") + 1] == "1500"
        assert command[command.index("--io-threads") + 1] == "4"
        assert command[command.index("--dense-weights") + 1] == "mmap"
        assert "--moe-stream" in command
        assert command[command.index("--temp") + 1] == "0"
        assert command[command.index("--seed") + 1] == "1"
        assert "--no-think" in command
        assert not {"--ngram", "--draft", "--prefetch", "--overlap"}.intersection(command)


def test_process_environment_includes_rocm_and_engine_paths(tmp_path: Path) -> None:
    config = HarnessConfig(engine=Path("engine.exe"), model=Path("model.gguf"), repo_root=tmp_path)
    entries = _process_environment(config)["PATH"].split(os.pathsep)

    assert r"C:\Program Files\AMD\ROCm\7.1\bin" in entries
    assert r"C:\Users\zacha\BigMoeOnEdge\build-hip\bin" in entries


def test_consolidated_summary_and_markdown_expose_stability_fields() -> None:
    report: dict[str, object] = {
        "status": "ok",
        "throughput": {
            "accepted_tok_s": 41.5,
            "p_ge_30": 0.75,
            "p_ge_40": 0.5,
            "p1": 28.0,
            "p50": 39.0,
            "p90": 45.0,
            "p95": 46.0,
            "p99": 47.0,
            "worst_window": {"tokens_per_second": 22.0},
        },
    }
    spec = build_default_ladder()[1]

    summary = build_consolidated_summary([(spec, report, 0, False)])
    markdown = render_markdown_summary(summary)

    runs = summary["runs"]
    assert isinstance(runs, list)
    entry = runs[0]
    assert isinstance(entry, dict)
    throughput = entry["throughput"]
    assert isinstance(throughput, dict)
    assert throughput["accepted_tok_s"] == 41.5
    assert "accepted tok/s" in markdown
    assert "P>=30" in markdown
    assert "worst" in markdown


def test_consolidated_summary_marks_timeout_without_losing_report(tmp_path: Path) -> None:
    spec = build_default_ladder()[0]
    report: dict[str, object] = {"status": "insufficient_evidence", "throughput": None}

    summary = build_consolidated_summary([(spec, report, None, True)])

    runs = summary["runs"]
    assert isinstance(runs, list)
    entry = runs[0]
    assert isinstance(entry, dict)
    assert entry["status"] == "timeout"
    assert entry["report"] == report
