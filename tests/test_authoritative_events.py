from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "authoritative_events.py"


def load_module():
    spec = importlib.util.spec_from_file_location("authoritative_events", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_progress_adapter_emits_elapsed_target_only_events(tmp_path: Path) -> None:
    module = load_module()
    progress = tmp_path / "progress.log"
    output = tmp_path / "events.jsonl"
    progress.write_text(
        "BMOE_PROGRESS {\"step\":1,\"wall_ms\":40.0,\"read_mb\":1.0}\n"
        "BMOE_PROGRESS {\"step\":2,\"wall_ms\":60.0,\"read_mb\":0.0}\n",
        encoding="utf-8",
    )

    events = module.parse_progress(progress, "chat")
    output.write_text("\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8")
    decoded = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert [event["accepted"] for event in decoded] == [1, 1]
    assert [event["drafted"] for event in decoded] == [0, 0]
    assert [event["rejected"] for event in decoded] == [0, 0]
    assert [event["timestamp_s"] for event in decoded] == [0.04, 0.1]


def test_progress_adapter_rejects_missing_progress(tmp_path: Path) -> None:
    module = load_module()
    progress = tmp_path / "empty.log"
    progress.write_text("model failed\n", encoding="utf-8")

    try:
        module.parse_progress(progress, "chat")
    except ValueError as exc:
        assert "no BMOE_PROGRESS" in str(exc)
    else:
        raise AssertionError("missing progress must fail closed")
