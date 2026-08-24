"""Tests for the non-synthetic physical telemetry sampler."""

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "tools"))

from physical_telemetry_harness import CounterSnapshot, TelemetrySampler  # noqa: E402


@dataclass
class ManualClock:
    now: float = 100.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, duration: float) -> None:
        self.now += duration


class SequenceSource:
    def __init__(self, snapshots: list[CounterSnapshot]) -> None:
        self._snapshots = iter(snapshots)

    def read(self) -> CounterSnapshot:
        return next(self._snapshots)


class TestPhysicalTelemetrySampler(unittest.TestCase):
    def test_windows_are_non_overlapping_and_rates_use_window_deltas(self) -> None:
        clock = ManualClock()
        source = SequenceSource(
            [
                CounterSnapshot(
                    accepted_tokens=0,
                    process_cpu_time_s=10.0,
                    process_gpu_percent=11.0,
                    vram_bytes=100,
                    committed_memory_bytes=200,
                    physical_disk_read_bytes=1_000,
                    pcie_h2d_bytes=2_000,
                    cache_hits=5,
                    cache_lookups=10,
                ),
                CounterSnapshot(
                    accepted_tokens=5,
                    process_cpu_time_s=10.2,
                    process_gpu_percent=22.0,
                    vram_bytes=110,
                    committed_memory_bytes=210,
                    physical_disk_read_bytes=2_000,
                    pcie_h2d_bytes=2_500,
                    cache_hits=9,
                    cache_lookups=15,
                ),
                CounterSnapshot(
                    accepted_tokens=9,
                    process_cpu_time_s=10.4,
                    process_gpu_percent=33.0,
                    vram_bytes=120,
                    committed_memory_bytes=220,
                    physical_disk_read_bytes=2_600,
                    pcie_h2d_bytes=3_100,
                    cache_hits=12,
                    cache_lookups=19,
                ),
                CounterSnapshot(
                    accepted_tokens=12,
                    process_cpu_time_s=10.6,
                    process_gpu_percent=44.0,
                    vram_bytes=130,
                    committed_memory_bytes=230,
                    physical_disk_read_bytes=3_200,
                    pcie_h2d_bytes=3_900,
                    cache_hits=15,
                    cache_lookups=22,
                ),
            ]
        )
        sampler = TelemetrySampler(
            source,
            interval_s=1.0,
            logical_cpu_count=4,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
            wall_clock=lambda: "2026-08-24T00:00:00+00:00",
        )

        samples = list(sampler.collect(windows=2))

        self.assertEqual(
            [(s.window_start_monotonic_s, s.window_end_monotonic_s) for s in samples],
            [(100.0, 101.0), (101.0, 102.0)],
        )
        self.assertEqual([s.accepted_tokens for s in samples], [5, 3])
        self.assertEqual([s.accepted_tok_s for s in samples], [5.0, 3.0])
        self.assertEqual([s.physical_disk_read_bytes for s in samples], [1_000, 600])
        self.assertEqual([s.pcie_h2d_bytes for s in samples], [500, 800])
        self.assertEqual([s.cache_hit_rate for s in samples], [0.8, 1.0])
        self.assertAlmostEqual(samples[0].process_cpu_percent, 5.0)

    def test_missing_counters_remain_unavailable_instead_of_becoming_zero(self) -> None:
        clock = ManualClock()
        source = SequenceSource(
            [
                CounterSnapshot(accepted_tokens=10),
                CounterSnapshot(accepted_tokens=11),
            ]
        )
        sampler = TelemetrySampler(
            source,
            interval_s=1.0,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
            wall_clock=lambda: "2026-08-24T00:00:00+00:00",
        )

        sample = next(sampler.collect(windows=1))

        self.assertEqual(sample.accepted_tok_s, 1.0)
        self.assertIsNone(sample.physical_disk_read_bytes)
        self.assertIsNone(sample.process_gpu_percent)
        self.assertIn("physical_disk_read_bytes", sample.unavailable_counters)


if __name__ == "__main__":
    unittest.main()
