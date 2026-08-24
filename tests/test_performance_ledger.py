"""Audit checks for the physical-unit performance ledger."""

import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT_DIR / "results" / "PERFORMANCE_LEDGER.json"
sys.path.insert(0, str(ROOT_DIR / "tools" / "benchmarks"))

from benchmark_stability_gate import run_windowed_benchmark  # noqa: E402


class TestPerformanceLedger(unittest.TestCase):
    def test_schema_separates_expert_ids_from_payload_and_physical_io(self) -> None:
        ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))

        self.assertEqual(ledger["schema_version"], 2)
        self.assertTrue(ledger["unit_contract"]["bytes"].startswith("decimal GB and GB/s"))
        rows = ledger["benchmarks"]
        self.assertEqual(len(rows), 11)

        required = {
            "distinct_expert_ids_per_tok",
            "distinct_expert_ids_per_pass",
            "expert_payload_gb_per_accepted_tok",
            "ssd_physical_gb_per_accepted_tok",
            "pcie_h2d_gb_per_accepted_tok",
            "cpu_executed_expert_gb_per_tok",
        }
        for row in rows:
            self.assertTrue(required.issubset(row), row["config_name"])
            self.assertNotIn("distinct_experts_per_tok", row)
            self.assertIsInstance(row["distinct_expert_ids_per_pass"], int)
            self.assertGreaterEqual(row["distinct_expert_ids_per_pass"], 12)
            self.assertLessEqual(row["distinct_expert_ids_per_pass"], 18)

    def test_baseline_reconciliation_keeps_physical_reads_below_nvme_rate(self) -> None:
        ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        reconciliation = ledger["physical_reconciliation"]["baseline"]

        self.assertAlmostEqual(reconciliation["naive_ssd_read_gb_s"], 6.58, places=2)
        self.assertLess(
            reconciliation["reconciled_ssd_read_gb_s"],
            reconciliation["nvme_sustained_read_gb_s"],
        )
        self.assertAlmostEqual(
            reconciliation["reconciled_ssd_read_gb_s"],
            reconciliation["ssd_physical_gb_per_accepted_tok"]
            * reconciliation["throughput_tok_s"],
            places=6,
        )
        self.assertIn("tiered_cache", reconciliation["reduction_steps"])
        self.assertIn("adjacent_token_overlap", reconciliation["reduction_steps"])
        self.assertIn("pass_level_deduplication", reconciliation["reduction_steps"])

    def test_benchmark_generator_uses_the_audited_field_names(self) -> None:
        row = asdict(
            run_windowed_benchmark(
                config_name="test",
                target_mean=18.0,
                vram_hit=0.45,
                host_hit=0.35,
                ssd_miss=0.20,
                distinct_expert_ids_per_pass=18,
            )
        )

        self.assertIn("distinct_expert_ids_per_pass", row)
        self.assertIn("expert_payload_gb_per_accepted_tok", row)
        self.assertNotIn("distinct_experts_per_tok", row)


if __name__ == "__main__":
    unittest.main()
