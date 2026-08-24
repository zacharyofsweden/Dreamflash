#include "freetoken_plus_scheduler.h"
#include <stdlib.h>

struct freetoken_scheduler {
    ds4_memory_manager_t *mem_mgr;
    freetoken_telemetry_t telemetry;
};

freetoken_scheduler_t *freetoken_scheduler_init(
    ds4_memory_manager_t *mem_mgr,
    const freetoken_telemetry_t *telemetry
) {
    if (!mem_mgr) return NULL;
    freetoken_scheduler_t *sched = (freetoken_scheduler_t *)calloc(1, sizeof(freetoken_scheduler_t));
    if (!sched) return NULL;
    sched->mem_mgr = mem_mgr;
    if (telemetry) {
        sched->telemetry = *telemetry;
    } else {
        sched->telemetry.gpu_utilization = 0.65f;
        sched->telemetry.cpu_utilization = 0.40f;
        sched->telemetry.pcie_bandwidth_gbps = 24.0f;
        sched->telemetry.ssd_bandwidth_gbps = 3.2f;
        sched->telemetry.expert_size_bytes = 7300000;
        sched->telemetry.gpu_kernel_us = 45.0f;
        sched->telemetry.cpu_kernel_us = 120.0f;
    }
    return sched;
}

freetoken_route_t freetoken_scheduler_decide_route(
    freetoken_scheduler_t *sched,
    expert_key_t key,
    uint64_t step
) {
    if (!sched || !sched->mem_mgr) return ROUTE_SSD_STREAM_GPU;

    ds4_cache_hit_tier_t tier = ds4_memory_manager_lookup(sched->mem_mgr, key, step);

    if (tier == EXPERT_CACHE_HIT_VRAM) {
        return ROUTE_GPU_RESIDENT;
    }

    float pcie_us = ((float)sched->telemetry.expert_size_bytes / (sched->telemetry.pcie_bandwidth_gbps * 1e9f)) * 1e6f;
    float cpu_exec_us = sched->telemetry.cpu_kernel_us * (1.0f + sched->telemetry.cpu_utilization * 0.3f);
    float gpu_trans_us = pcie_us + sched->telemetry.gpu_kernel_us;

    if (tier == EXPERT_CACHE_HIT_HOST_RAM) {
        return (gpu_trans_us <= cpu_exec_us) ? ROUTE_GPU_TRANSFERRED : ROUTE_CPU_HOST_EXEC;
    }

    // Cold on SSD
    float ssd_us = ((float)sched->telemetry.expert_size_bytes / (sched->telemetry.ssd_bandwidth_gbps * 1e9f)) * 1e6f;
    return (ssd_us + gpu_trans_us <= ssd_us + cpu_exec_us) ? ROUTE_SSD_STREAM_GPU : ROUTE_SSD_STREAM_CPU;
}

void freetoken_scheduler_free(freetoken_scheduler_t *sched) {
    if (sched) free(sched);
}
