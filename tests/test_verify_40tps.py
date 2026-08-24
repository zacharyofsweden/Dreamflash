"""Focused contracts for the hostile verification harness."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "verify_40tps.py"


def load_harness():
    if not MODULE_PATH.exists():
        raise AssertionError(f"verification harness is missing: {MODULE_PATH}")
    spec = importlib.util.spec_from_file_location("verify_40tps", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError("could not load verification harness")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_replay_windows_are_adjacent_and_cover_each_workload() -> None:
    harness = load_harness()
    windows = harness.build_replay_windows(total_windows=16, seed=7)

    assert len(windows) == 16
    assert {window.workload_id for window in windows} == set(harness.WORKLOADS)
    for previous, current in zip(windows, windows[1:]):
        assert current.start_s == previous.end_s
        assert current.start_s >= 0.0
        assert current.end_s - current.start_s == 1.0


def test_gate_probability_uses_all_windows_in_the_denominator() -> None:
    harness = load_harness()
    gates = harness.evaluate_gates([30.0, 30.0, 29.0, 60.0])

    assert gates[30.0].window_count == 4
    assert gates[30.0].passing_windows == 3
    assert gates[30.0].probability == 0.75
    assert gates[30.0].passes is False
