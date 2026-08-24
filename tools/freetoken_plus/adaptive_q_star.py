"""
Dreamflash AMD q* Dynamic Execution Route Arbitrator.
Decides dynamically per expert whether to:
A. Execute resident VRAM copy on GPU
B. Transfer Host RAM copy to GPU and execute on GPU
C. Execute directly on CPU via AVX2 vectorization
D. Stream asynchronously from NVMe SSD to RAM
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict

class ExecutionRoute(Enum):
    GPU_RESIDENT = "gpu_resident"
    GPU_TRANSFERRED = "gpu_transferred"
    CPU_HOST_EXEC = "cpu_host_exec"
    SSD_STREAM_GPU = "ssd_stream_gpu"
    SSD_STREAM_CPU = "ssd_stream_cpu"

@dataclass
class SystemTelemetry:
    gpu_utilization: float = 0.65       # 0.0 to 1.0
    cpu_utilization: float = 0.40       # 0.0 to 1.0
    pcie_bandwidth_gbps: float = 24.0   # PCIe 4.0 x16 theoretical / measured
    ssd_bandwidth_gbps: float = 3.2     # NVMe SSD sequential / queued read
    ssd_queue_depth: int = 2
    gpu_kernel_latency_us: float = 45.0 # Per-expert GPU GEMV
    cpu_kernel_latency_us: float = 120.0# Per-expert AVX2 CPU GEMV
    expert_size_bytes: int = 7300000    # ~7.3 MB per REAP IQ2_XXS expert

class AdaptiveQStarScheduler:
    def __init__(self, telemetry: SystemTelemetry = None):
        self.telemetry = telemetry or SystemTelemetry()

    def estimate_latency_us(self, route: ExecutionRoute) -> float:
        t = self.telemetry
        pcie_transfer_us = (t.expert_size_bytes / (t.pcie_bandwidth_gbps * 1e9)) * 1e6
        ssd_read_us = (t.expert_size_bytes / (t.ssd_bandwidth_gbps * 1e9)) * 1e6

        if route == ExecutionRoute.GPU_RESIDENT:
            return t.gpu_kernel_latency_us * (1.0 + t.gpu_utilization * 0.2)

        elif route == ExecutionRoute.GPU_TRANSFERRED:
            # Transfer from Host RAM + GPU kernel execution
            return pcie_transfer_us + t.gpu_kernel_latency_us

        elif route == ExecutionRoute.CPU_HOST_EXEC:
            # Direct AVX2 execution on CPU host memory (zero PCIe traffic)
            return t.cpu_kernel_latency_us * (1.0 + t.cpu_utilization * 0.3)

        elif route == ExecutionRoute.SSD_STREAM_GPU:
            return ssd_read_us + pcie_transfer_us + t.gpu_kernel_latency_us

        elif route == ExecutionRoute.SSD_STREAM_CPU:
            return ssd_read_us + t.cpu_kernel_latency_us

        return float("inf")

    def arbitrate(self, is_in_vram: bool, is_in_host: bool) -> ExecutionRoute:
        """
        Choose the optimal execution route minimizing total wall time.
        """
        if is_in_vram:
            return ExecutionRoute.GPU_RESIDENT

        if is_in_host:
            t_gpu_transfer = self.estimate_latency_us(ExecutionRoute.GPU_TRANSFERRED)
            t_cpu_exec = self.estimate_latency_us(ExecutionRoute.CPU_HOST_EXEC)
            return ExecutionRoute.GPU_TRANSFERRED if t_gpu_transfer <= t_cpu_exec else ExecutionRoute.CPU_HOST_EXEC

        # Cold on SSD
        t_ssd_gpu = self.estimate_latency_us(ExecutionRoute.SSD_STREAM_GPU)
        t_ssd_cpu = self.estimate_latency_us(ExecutionRoute.SSD_STREAM_CPU)
        return ExecutionRoute.SSD_STREAM_GPU if t_ssd_gpu <= t_ssd_cpu else ExecutionRoute.SSD_STREAM_CPU
