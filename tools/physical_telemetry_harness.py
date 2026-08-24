"""Collect physical Windows telemetry during an inference benchmark.

The collector samples one process and emits non-overlapping windows. Windows
PDH supplies disk/GPU counters; Win32 supplies process CPU and committed
memory. PCIe H2D and cache counters are accepted only from a real PDH counter
or a benchmark-maintained cumulative JSON file. Missing counters stay null.

Examples::

    python tools/physical_telemetry_harness.py --pid 1234 --metrics-file run.json
    python tools/physical_telemetry_harness.py --metrics-file run.json \
        --output results/physical_telemetry.json --command python benchmark.py
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Protocol


@dataclass(frozen=True, slots=True)
class CounterSnapshot:
    """Cumulative counters and gauges read at one instant.

    Byte counters must be monotonically increasing. Rate fields are gauges
    reported by the operating system or a vendor counter provider.
    """

    accepted_tokens: int | None = None
    process_cpu_time_s: float | None = None
    process_gpu_percent: float | None = None
    vram_bytes: int | None = None
    committed_memory_bytes: int | None = None
    physical_disk_read_bytes: int | None = None
    physical_disk_read_rate_bps: float | None = None
    pcie_h2d_bytes: int | None = None
    pcie_h2d_rate_bps: float | None = None
    cache_hits: int | None = None
    cache_lookups: int | None = None


class CounterSource(Protocol):
    def read(self) -> CounterSnapshot:
        """Read one snapshot without fabricating unavailable values."""


@dataclass(frozen=True, slots=True)
class TelemetrySample:
    wall_clock_timestamp_utc: str
    window_start_monotonic_s: float
    window_end_monotonic_s: float
    window_duration_s: float
    accepted_tokens: int | None
    accepted_tok_s: float | None
    process_cpu_percent: float | None
    process_gpu_percent: float | None
    vram_bytes: int | None
    committed_memory_bytes: int | None
    physical_disk_read_bytes: int | None
    physical_disk_read_rate_bps: float | None
    pcie_h2d_bytes: int | None
    pcie_h2d_rate_bps: float | None
    cache_hits: int | None
    cache_lookups: int | None
    cache_hit_rate: float | None
    unavailable_counters: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["unavailable_counters"] = list(self.unavailable_counters)
        return result


def _delta(new: int | float | None, old: int | float | None) -> int | float | None:
    if new is None or old is None or new < old:
        return None
    return new - old


def _rate(value: int | float | None, duration_s: float) -> float | None:
    return float(value) / duration_s if value is not None and duration_s > 0 else None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TelemetrySampler:
    """Turn cumulative counter snapshots into non-overlapping time windows."""

    def __init__(
        self,
        source: CounterSource,
        *,
        interval_s: float = 1.0,
        logical_cpu_count: int | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        wall_clock: Callable[[], str] = _utc_now_iso,
    ) -> None:
        if interval_s <= 0:
            raise ValueError("interval_s must be positive")
        self.source = source
        self.interval_s = interval_s
        self.logical_cpu_count = max(1, logical_cpu_count or (os.cpu_count() or 1))
        self.monotonic = monotonic
        self.sleep = sleep
        self.wall_clock = wall_clock

    def sample_window(self) -> TelemetrySample:
        start = self.monotonic()
        before = self.source.read()
        target_end = start + self.interval_s
        self.sleep(max(0.0, target_end - self.monotonic()))
        end = self.monotonic()
        if end <= start:
            end = target_end
        after = self.source.read()
        duration = end - start

        accepted_tokens = _delta(after.accepted_tokens, before.accepted_tokens)
        cpu_delta = _delta(after.process_cpu_time_s, before.process_cpu_time_s)
        process_cpu_percent = (
            100.0 * float(cpu_delta) / duration / self.logical_cpu_count
            if cpu_delta is not None
            else None
        )
        disk_bytes = _delta(after.physical_disk_read_bytes, before.physical_disk_read_bytes)
        disk_rate = after.physical_disk_read_rate_bps
        if disk_bytes is None and disk_rate is not None:
            disk_bytes = int(round(disk_rate * duration))
        if disk_rate is None:
            disk_rate = _rate(disk_bytes, duration)

        pcie_bytes = _delta(after.pcie_h2d_bytes, before.pcie_h2d_bytes)
        pcie_rate = after.pcie_h2d_rate_bps
        if pcie_bytes is None and pcie_rate is not None:
            pcie_bytes = int(round(pcie_rate * duration))
        if pcie_rate is None:
            pcie_rate = _rate(pcie_bytes, duration)

        cache_hits = _delta(after.cache_hits, before.cache_hits)
        cache_lookups = _delta(after.cache_lookups, before.cache_lookups)
        cache_hit_rate = (
            float(cache_hits) / float(cache_lookups)
            if cache_hits is not None and cache_lookups is not None and cache_lookups > 0
            else None
        )

        unavailable = tuple(
            name
            for name, value in {
                "accepted_tokens": accepted_tokens,
                "process_cpu_percent": process_cpu_percent,
                "process_gpu_percent": after.process_gpu_percent,
                "vram_bytes": after.vram_bytes,
                "committed_memory_bytes": after.committed_memory_bytes,
                "physical_disk_read_bytes": disk_bytes,
                "physical_disk_read_rate_bps": disk_rate,
                "pcie_h2d_bytes": pcie_bytes,
                "pcie_h2d_rate_bps": pcie_rate,
                "cache_hits": cache_hits,
                "cache_lookups": cache_lookups,
                "cache_hit_rate": cache_hit_rate,
            }.items()
            if value is None
        )

        return TelemetrySample(
            wall_clock_timestamp_utc=self.wall_clock(),
            window_start_monotonic_s=start,
            window_end_monotonic_s=end,
            window_duration_s=duration,
            accepted_tokens=int(accepted_tokens) if accepted_tokens is not None else None,
            accepted_tok_s=_rate(accepted_tokens, duration),
            process_cpu_percent=process_cpu_percent,
            process_gpu_percent=after.process_gpu_percent,
            vram_bytes=after.vram_bytes,
            committed_memory_bytes=after.committed_memory_bytes,
            physical_disk_read_bytes=int(disk_bytes) if disk_bytes is not None else None,
            physical_disk_read_rate_bps=disk_rate,
            pcie_h2d_bytes=int(pcie_bytes) if pcie_bytes is not None else None,
            pcie_h2d_rate_bps=pcie_rate,
            cache_hits=int(cache_hits) if cache_hits is not None else None,
            cache_lookups=int(cache_lookups) if cache_lookups is not None else None,
            cache_hit_rate=cache_hit_rate,
            unavailable_counters=unavailable,
        )

    def collect(
        self,
        *,
        windows: int | None = None,
        duration_s: float | None = None,
    ) -> Iterable[TelemetrySample]:
        if (windows is None) == (duration_s is None):
            raise ValueError("provide exactly one of windows or duration_s")
        if windows is not None:
            if windows < 0:
                raise ValueError("windows must not be negative")
            for _ in range(windows):
                yield self.sample_window()
            return

        if duration_s is None or duration_s <= 0:
            raise ValueError("duration_s must be positive")
        deadline = self.monotonic() + duration_s
        while self.monotonic() < deadline:
            yield self.sample_window()


def _metric_value(payload: dict[str, object], key: str) -> int | float | None:
    value = payload.get(key)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _integer_metric(payload: dict[str, object], key: str) -> int | None:
    value = _metric_value(payload, key)
    return int(value) if value is not None else None


def _float_metric(payload: dict[str, object], key: str) -> float | None:
    value = _metric_value(payload, key)
    return float(value) if value is not None else None


class JsonMetricsSource:
    """Read cumulative benchmark counters from a JSON file updated in-place."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.last_error: str | None = None

    def read(self) -> CounterSnapshot:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("metrics file must contain a JSON object")
            counters = payload.get("counters", payload)
            if not isinstance(counters, dict):
                raise ValueError("metrics.counters must be a JSON object")
            self.last_error = None
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            self.last_error = str(exc)
            return CounterSnapshot()

        return CounterSnapshot(
            accepted_tokens=_integer_metric(counters, "accepted_tokens"),
            process_gpu_percent=_float_metric(counters, "process_gpu_percent"),
            vram_bytes=_integer_metric(counters, "vram_bytes"),
            committed_memory_bytes=_integer_metric(counters, "committed_memory_bytes"),
            physical_disk_read_bytes=_integer_metric(counters, "physical_disk_read_bytes"),
            physical_disk_read_rate_bps=_float_metric(counters, "physical_disk_read_rate_bps"),
            pcie_h2d_bytes=_integer_metric(counters, "pcie_h2d_bytes"),
            pcie_h2d_rate_bps=_float_metric(counters, "pcie_h2d_rate_bps"),
            cache_hits=_integer_metric(counters, "cache_hits"),
            cache_lookups=_integer_metric(counters, "cache_lookups"),
        )


class CompositeCounterSource:
    """Prefer OS counters and fill only missing channels from app counters."""

    _FIELDS = tuple(CounterSnapshot.__dataclass_fields__)

    def __init__(self, primary: CounterSource, secondary: CounterSource) -> None:
        self.primary = primary
        self.secondary = secondary

    def read(self) -> CounterSnapshot:
        first = self.primary.read()
        second = self.secondary.read()
        values = {
            field: getattr(first, field)
            if getattr(first, field) is not None
            else getattr(second, field)
            for field in self._FIELDS
        }
        return CounterSnapshot(**values)


if os.name == "nt":
    _DWORD = ctypes.c_uint32
    _PDH_STATUS = _DWORD
    _HQUERY = ctypes.c_void_p
    _HCOUNTER = ctypes.c_void_p
    _ERROR_SUCCESS = 0
    _PDH_MORE_DATA = 0x800007D2
    _PDH_FMT_DOUBLE = 0x00000200
    _PDH_FMT_LARGE = 0x00000400
    _PDH_FMT_NOCAP100 = 0x00000040

    class _PdhValueUnion(ctypes.Union):
        _fields_ = [
            ("long_value", ctypes.c_long),
            ("double_value", ctypes.c_double),
            ("large_value", ctypes.c_longlong),
            ("wide_string_value", ctypes.c_wchar_p),
            ("void_value", ctypes.c_void_p),
        ]

    class _PdhFmtValue(ctypes.Structure):
        _fields_ = [("status", _DWORD), ("value", _PdhValueUnion)]

    class _PdhFmtItem(ctypes.Structure):
        _fields_ = [("name", ctypes.c_wchar_p), ("value", _PdhFmtValue)]

    class _FileTime(ctypes.Structure):
        _fields_ = [("low", _DWORD), ("high", _DWORD)]

    class _ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", _DWORD),
            ("page_fault_count", _DWORD),
            ("peak_working_set_size", ctypes.c_size_t),
            ("working_set_size", ctypes.c_size_t),
            ("quota_peak_paged_pool_usage", ctypes.c_size_t),
            ("quota_paged_pool_usage", ctypes.c_size_t),
            ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
            ("quota_non_paged_pool_usage", ctypes.c_size_t),
            ("pagefile_usage", ctypes.c_size_t),
            ("peak_pagefile_usage", ctypes.c_size_t),
            ("private_usage", ctypes.c_size_t),
        ]


class _PdhQuery:
    def __init__(
        self,
        scalar_paths: dict[str, tuple[str, bool]],
        array_paths: dict[str, tuple[str, bool]],
    ) -> None:
        if os.name != "nt":
            raise OSError("Windows PDH is available only on Windows")
        self._pdh = ctypes.WinDLL("pdh")
        self._configure_functions()
        self._query = _HQUERY()
        self._check(self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query)), "PdhOpenQueryW")
        self.scalars: dict[str, tuple[_HCOUNTER, bool]] = {}
        self.arrays: dict[str, tuple[_HCOUNTER, bool]] = {}
        self.unavailable: dict[str, str] = {}
        for name, (path, is_bytes) in scalar_paths.items():
            self._add(self.scalars, name, path, is_bytes)
        for name, (path, is_bytes) in array_paths.items():
            self._add(self.arrays, name, path, is_bytes)
        self.collect()

    def _configure_functions(self) -> None:
        self._pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, _DWORD, ctypes.POINTER(_HQUERY)]
        self._pdh.PdhOpenQueryW.restype = _PDH_STATUS
        self._pdh.PdhAddEnglishCounterW.argtypes = [
            _HQUERY,
            ctypes.c_wchar_p,
            ctypes.c_size_t,
            ctypes.POINTER(_HCOUNTER),
        ]
        self._pdh.PdhAddEnglishCounterW.restype = _PDH_STATUS
        self._pdh.PdhCollectQueryData.argtypes = [_HQUERY]
        self._pdh.PdhCollectQueryData.restype = _PDH_STATUS
        self._pdh.PdhGetFormattedCounterValue.argtypes = [
            _HCOUNTER,
            _DWORD,
            ctypes.POINTER(_DWORD),
            ctypes.POINTER(_PdhFmtValue),
        ]
        self._pdh.PdhGetFormattedCounterValue.restype = _PDH_STATUS
        self._pdh.PdhGetFormattedCounterArrayW.argtypes = [
            _HCOUNTER,
            _DWORD,
            ctypes.POINTER(_DWORD),
            ctypes.POINTER(_DWORD),
            ctypes.c_void_p,
        ]
        self._pdh.PdhGetFormattedCounterArrayW.restype = _PDH_STATUS
        self._pdh.PdhCloseQuery.argtypes = [_HQUERY]
        self._pdh.PdhCloseQuery.restype = _PDH_STATUS

    @staticmethod
    def _check(status: int, operation: str) -> None:
        if status != _ERROR_SUCCESS:
            raise OSError(f"{operation} failed with PDH status 0x{status:08x}")

    def _add(
        self,
        target: dict[str, tuple[_HCOUNTER, bool]],
        name: str,
        path: str,
        is_bytes: bool,
    ) -> None:
        counter = _HCOUNTER()
        status = self._pdh.PdhAddEnglishCounterW(self._query, path, 0, ctypes.byref(counter))
        if status == _ERROR_SUCCESS:
            target[name] = (counter, is_bytes)
        else:
            self.unavailable[name] = f"{path}: PDH status 0x{status:08x}"

    def collect(self) -> None:
        status = self._pdh.PdhCollectQueryData(self._query)
        if status not in (_ERROR_SUCCESS, _PDH_MORE_DATA):
            self.unavailable["pdh_query"] = f"PDH status 0x{status:08x}"

    def scalar(self, name: str) -> int | float | None:
        item = self.scalars.get(name)
        if item is None:
            return None
        counter, is_bytes = item
        value = _PdhFmtValue()
        flags = _PDH_FMT_LARGE if is_bytes else _PDH_FMT_DOUBLE | _PDH_FMT_NOCAP100
        status = self._pdh.PdhGetFormattedCounterValue(counter, flags, None, ctypes.byref(value))
        if status != _ERROR_SUCCESS or value.status != _ERROR_SUCCESS:
            return None
        return int(value.value.large_value) if is_bytes else float(value.value.double_value)

    def array(self, name: str) -> list[tuple[str, int | float]]:
        item = self.arrays.get(name)
        if item is None:
            return []
        counter, is_bytes = item
        flags = _PDH_FMT_LARGE if is_bytes else _PDH_FMT_DOUBLE | _PDH_FMT_NOCAP100
        size = _DWORD(0)
        count = _DWORD(0)
        status = self._pdh.PdhGetFormattedCounterArrayW(
            counter, flags, ctypes.byref(size), ctypes.byref(count), None
        )
        if status not in (_ERROR_SUCCESS, _PDH_MORE_DATA) or size.value == 0:
            return []
        buffer = ctypes.create_string_buffer(size.value)
        status = self._pdh.PdhGetFormattedCounterArrayW(
            counter, flags, ctypes.byref(size), ctypes.byref(count), buffer
        )
        if status != _ERROR_SUCCESS:
            return []
        rows = ctypes.cast(buffer, ctypes.POINTER(_PdhFmtItem))
        result: list[tuple[str, int | float]] = []
        for index in range(count.value):
            row = rows[index]
            if row.value.status != _ERROR_SUCCESS or not row.name:
                continue
            number = row.value.value.large_value if is_bytes else row.value.value.double_value
            result.append((row.name, int(number) if is_bytes else float(number)))
        return result

    def close(self) -> None:
        if self._query:
            self._pdh.PdhCloseQuery(self._query)
            self._query = _HQUERY()

    def __enter__(self) -> "_PdhQuery":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _pid_in_instance(instance_name: str, pid: int) -> bool:
    needle = f"pid_{pid}_"
    return needle in instance_name.lower()


class WindowsPhysicalCounterSource:
    """Read process and hardware counters from Windows without simulation."""

    def __init__(
        self,
        pid: int,
        *,
        disk_counter: str = r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
        committed_counter: str = r"\Memory\Committed Bytes",
        pcie_h2d_counter: str | None = None,
    ) -> None:
        if os.name != "nt":
            raise OSError("WindowsPhysicalCounterSource requires Windows")
        self.pid = pid
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._psapi = ctypes.WinDLL("psapi", use_last_error=True)
        self._configure_os_functions()
        self._handle = self._kernel32.OpenProcess(0x1000, False, pid)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        scalar_paths: dict[str, tuple[str, bool]] = {
            "disk": (disk_counter, False),
            "committed": (committed_counter, True),
        }
        if pcie_h2d_counter:
            scalar_paths["pcie"] = (pcie_h2d_counter, False)
        self._pdh = _PdhQuery(
            scalar_paths,
            {
                "gpu": (r"\GPU Engine(*)\Utilization Percentage", False),
                "vram": (r"\GPU Process Memory(*)\Dedicated Usage", True),
            },
        )

    def _configure_os_functions(self) -> None:
        self._kernel32.GetProcessTimes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
        ]
        self._kernel32.GetProcessTimes.restype = ctypes.c_bool
        self._kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        self._kernel32.CloseHandle.restype = ctypes.c_bool
        self._psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCountersEx),
            _DWORD,
        ]
        self._psapi.GetProcessMemoryInfo.restype = ctypes.c_bool

    def _cpu_time_s(self) -> float | None:
        creation = _FileTime()
        exit_time = _FileTime()
        kernel = _FileTime()
        user = _FileTime()
        if not self._kernel32.GetProcessTimes(
            self._handle,
            ctypes.byref(creation),
            ctypes.byref(exit_time),
            ctypes.byref(kernel),
            ctypes.byref(user),
        ):
            return None
        kernel_ticks = (kernel.high << 32) | kernel.low
        user_ticks = (user.high << 32) | user.low
        return (kernel_ticks + user_ticks) / 10_000_000.0

    def _committed_memory_bytes(self) -> int | None:
        counters = _ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(counters)
        if not self._psapi.GetProcessMemoryInfo(
            self._handle, ctypes.byref(counters), ctypes.sizeof(counters)
        ):
            return None
        return int(counters.private_usage)

    def read(self) -> CounterSnapshot:
        self._pdh.collect()
        gpu_values = [
            float(value)
            for name, value in self._pdh.array("gpu")
            if _pid_in_instance(name, self.pid)
        ]
        vram_values = [
            int(value)
            for name, value in self._pdh.array("vram")
            if _pid_in_instance(name, self.pid)
        ]
        committed = self._committed_memory_bytes()
        if committed is None:
            committed_value = self._pdh.scalar("committed")
            committed = int(committed_value) if committed_value is not None else None
        return CounterSnapshot(
            process_cpu_time_s=self._cpu_time_s(),
            process_gpu_percent=sum(gpu_values) if gpu_values else None,
            vram_bytes=sum(vram_values) if vram_values else None,
            committed_memory_bytes=committed,
            physical_disk_read_rate_bps=self._pdh.scalar("disk"),
            pcie_h2d_rate_bps=self._pdh.scalar("pcie"),
        )

    @property
    def unavailable_counters(self) -> tuple[str, ...]:
        return tuple(sorted(self._pdh.unavailable))

    def close(self) -> None:
        self._pdh.close()
        if self._handle:
            self._kernel32.CloseHandle(self._handle)
            self._handle = None

    def __enter__(self) -> "WindowsPhysicalCounterSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, help="Existing inference process ID")
    parser.add_argument(
        "--command",
        nargs=argparse.REMAINDER,
        help="Launch and monitor a benchmark command after this option",
    )
    parser.add_argument(
        "--metrics-file",
        type=Path,
        help="Live cumulative JSON counters from the benchmark",
    )
    parser.add_argument("--output", type=Path, default=Path("results/physical_telemetry.json"))
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument(
        "--pcie-h2d-counter",
        help="Optional locale-neutral PDH counter path reporting PCIe H2D bytes/sec",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    child: subprocess.Popen[bytes] | None = None
    if args.command:
        child = subprocess.Popen(args.command)
        pid = child.pid
    elif args.pid:
        pid = args.pid
    else:
        print("provide --pid or --command", file=sys.stderr)
        return 2

    try:
        with WindowsPhysicalCounterSource(pid, pcie_h2d_counter=args.pcie_h2d_counter) as os_source:
            source: CounterSource = os_source
            metrics_source = JsonMetricsSource(args.metrics_file) if args.metrics_file else None
            if metrics_source:
                source = CompositeCounterSource(source, metrics_source)
            sampler = TelemetrySampler(source, interval_s=args.interval)
            if child:
                samples = []
                deadline = time.monotonic() + args.duration
                while child.poll() is None and time.monotonic() < deadline:
                    samples.append(sampler.sample_window())
                return_code = child.wait()
            else:
                samples = list(sampler.collect(duration_s=args.duration))
                return_code = 0
    except (OSError, ValueError) as exc:
        print(f"telemetry unavailable: {exc}", file=sys.stderr)
        if child:
            child.kill()
            child.wait()
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "host": socket.gethostname(),
        "pid": pid,
        "sample_interval_s": args.interval,
        "counter_sources": {
            "windows_pdh": True,
            "metrics_file": str(args.metrics_file) if args.metrics_file else None,
            "pcie_h2d_pdh_counter": args.pcie_h2d_counter,
            "windows_unavailable_counters": list(os_source.unavailable_counters),
        },
        "samples": [sample.to_dict() for sample in samples],
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
