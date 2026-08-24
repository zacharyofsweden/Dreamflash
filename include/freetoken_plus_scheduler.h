#ifndef FREETOKEN_PLUS_SCHEDULER_H
#define FREETOKEN_PLUS_SCHEDULER_H

#include <stddef.h>
#include <stdint.h>
#include "memory_manager.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ROUTE_GPU_RESIDENT = 0,
    ROUTE_GPU_TRANSFERRED = 1,
    ROUTE_CPU_HOST_EXEC = 2,
    ROUTE_SSD_STREAM_GPU = 3,
    ROUTE_SSD_STREAM_CPU = 4
} freetoken_route_t;

typedef struct {
    float gpu_utilization;
    float cpu_utilization;
    float pcie_bandwidth_gbps;
    float ssd_bandwidth_gbps;
    uint32_t expert_size_bytes;
    float gpu_kernel_us;
    float cpu_kernel_us;
} freetoken_telemetry_t;

typedef struct freetoken_scheduler freetoken_scheduler_t;

freetoken_scheduler_t *freetoken_scheduler_init(
    ds4_memory_manager_t *mem_mgr,
    const freetoken_telemetry_t *telemetry
);

freetoken_route_t freetoken_scheduler_decide_route(
    freetoken_scheduler_t *sched,
    expert_key_t key,
    uint64_t step
);

void freetoken_scheduler_free(freetoken_scheduler_t *sched);

#ifdef __cplusplus
}
#endif

#endif /* FREETOKEN_PLUS_SCHEDULER_H */
