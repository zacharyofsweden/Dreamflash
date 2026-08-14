// Three-Tier Expert Source (VRAM L1 -> RAM L2 -> SSD L3) for BigMoeOnEdge & Dreamflash.
//
// Implements the 3-tier expert memory hierarchy specified in the Dreamflash Architecture:
// - L1: VRAM Cache (fastest GPU execution, zero PCIe/SSD transfer on hit)
// - L2: Host System RAM Cache (warm expert cache, fast promotion to VRAM or RAM execution)
// - L3: SSD Storage (cold storage, unbuffered O_DIRECT streaming)
//
// Designed to minimize SSD misses per token (Target: <= 40-60 MB SSD reads/token).

#pragma once

#include "expert_source.h"
#include "config.h"
#include "recipe.h"
#include "../../src/moe/expert_stream_source.h"
#include "../../src/io/platform_io.h"
#include "../../src/io/file_reader.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_tensor;

namespace bmoe {

enum class CachePolicyMode {
    LRU,
    LFU,
    TinyLFU_Pinned
};

struct ThreeTierStats {
    uint64_t vram_hits = 0;
    uint64_t ram_hits = 0;
    uint64_t ssd_misses = 0;
    uint64_t ssd_bytes_read = 0;
    uint64_t ram_to_vram_bytes = 0;
    uint64_t vram_evictions = 0;
    uint64_t ram_evictions = 0;
    double total_read_seconds = 0.0;
    double total_mgmt_seconds = 0.0;
};

class ThreeTierExpertSource final : public IExpertSource {
public:
    ThreeTierExpertSource() = default;
    ~ThreeTierExpertSource() override;

    ThreeTierExpertSource(const ThreeTierExpertSource &) = delete;
    ThreeTierExpertSource & operator=(const ThreeTierExpertSource &) = delete;

    bool init(const std::vector<std::string> & shard_paths,
              int n_expert,
              int n_expert_used,
              int n_layer,
              const std::vector<LayerExperts> & layers,
              size_t vram_budget_bytes,
              size_t ram_budget_bytes,
              int io_threads = 4,
              bool o_direct = true,
              CachePolicyMode policy = CachePolicyMode::TinyLFU_Pinned);

    bool load_layer(int il, const int32_t * ids, int n_ids) override;
    void prefetch(int il, const int32_t * ids, int n_ids) override;
    void retain(int il, const int32_t * ids, int n_ids) override;

    void query_residency(int il, const int32_t * ids, int n_ids, uint8_t * out) const override;
    uint64_t expert_bytes(int il) const override;
    Stats stats() const override;
    ThreeTierStats tier_stats() const;

private:
    bool active_ = false;
    int n_expert_ = 0;
    int n_expert_used_ = 0;
    int n_layer_ = 0;
    size_t vram_budget_bytes_ = 0;
    size_t ram_budget_bytes_ = 0;
    int io_threads_ = 4;
    bool o_direct_ = true;

    std::vector<LayerExperts> layers_;
    std::vector<std::unique_ptr<FileReader>> readers_;

    CachePolicyMode policy_ = CachePolicyMode::TinyLFU_Pinned;

    // Tier 1 (VRAM) & Tier 2 (RAM) residency state per expert key = il * n_expert_ + e
    std::vector<uint8_t> in_vram_;
    std::vector<uint8_t> in_ram_;

    // Telemetry & metrics counters
    mutable std::mutex stats_mtx_;
    ThreeTierStats tier_stats_;
    Stats base_stats_;
};

} // namespace bmoe
