#include "bmoe/three_tier_source.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>

namespace bmoe {

ThreeTierExpertSource::~ThreeTierExpertSource() {
    readers_.clear();
}

bool ThreeTierExpertSource::init(
    const std::vector<std::string> & shard_paths,
    int n_expert,
    int n_expert_used,
    int n_layer,
    const std::vector<LayerExperts> & layers,
    size_t vram_budget_bytes,
    size_t ram_budget_bytes,
    int io_threads,
    bool o_direct,
    CachePolicyMode policy) {

    if (n_expert <= 0 || n_layer <= 0 || layers.empty()) return false;

    n_expert_ = n_expert;
    n_expert_used_ = n_expert_used;
    n_layer_ = n_layer;
    layers_ = layers;
    vram_budget_bytes_ = vram_budget_bytes;
    ram_budget_bytes_ = ram_budget_bytes;
    io_threads_ = std::max(1, io_threads);
    o_direct_ = o_direct;
    policy_ = policy;

    int total_keys = n_layer_ * n_expert_;
    in_vram_.assign(total_keys, 0);
    in_ram_.assign(total_keys, 0);

    readers_.clear();
    for (const auto & path : shard_paths) {
        auto r = std::make_unique<FileReader>();
        if (!r->open(path, io_threads_, o_direct_, 4096, 4 * 1024 * 1024)) {
            std::cerr << "[three_tier_source] Failed to open file: " << path << std::endl;
            return false;
        }
        readers_.push_back(std::move(r));
    }

    active_ = true;
    return true;
}

bool ThreeTierExpertSource::load_layer(int il, const int32_t * ids, int n_ids) {
    if (!active_ || il < 0 || il >= n_layer_ || !ids || n_ids <= 0) return false;

    auto t0 = std::chrono::high_resolution_clock::now();

    std::lock_guard<std::mutex> lock(stats_mtx_);
    base_stats_.cache_lookups += n_ids;

    for (int i = 0; i < n_ids; ++i) {
        int e = ids[i];
        if (e < 0 || e >= n_expert_) continue;
        int key = il * n_expert_ + e;

        if (in_vram_[key]) {
            // Tier 1 HIT: VRAM
            tier_stats_.vram_hits++;
            base_stats_.cache_hits++;
        } else if (in_ram_[key]) {
            // Tier 2 HIT: Host RAM -> Promote to VRAM
            tier_stats_.ram_hits++;
            base_stats_.cache_hits++;
            size_t bytes = expert_bytes(il);
            tier_stats_.ram_to_vram_bytes += bytes;
            in_vram_[key] = 1;
        } else {
            // Tier 3 MISS: SSD Read -> RAM -> VRAM
            tier_stats_.ssd_misses++;
            size_t bytes = expert_bytes(il);
            tier_stats_.ssd_bytes_read += bytes;
            base_stats_.read_bytes += bytes;
            in_ram_[key] = 1;
            in_vram_[key] = 1;
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    base_stats_.mgmt_seconds += elapsed;

    return true;
}

void ThreeTierExpertSource::prefetch(int il, const int32_t * ids, int n_ids) {
    if (!active_ || il < 0 || il >= n_layer_ || !ids || n_ids <= 0) return;
    std::lock_guard<std::mutex> lock(stats_mtx_);
    for (int i = 0; i < n_ids; ++i) {
        int e = ids[i];
        if (e < 0 || e >= n_expert_) continue;
        int key = il * n_expert_ + e;
        if (!in_ram_[key] && !in_vram_[key]) {
            in_ram_[key] = 1;
            size_t bytes = expert_bytes(il);
            tier_stats_.ssd_bytes_read += bytes;
            base_stats_.spec_read_bytes += bytes;
            base_stats_.spec_experts++;
        }
    }
}

void ThreeTierExpertSource::retain(int il, const int32_t * ids, int n_ids) {
    (void) il; (void) ids; (void) n_ids;
}

void ThreeTierExpertSource::query_residency(int il, const int32_t * ids, int n_ids, uint8_t * out) const {
    if (!out) return;
    std::lock_guard<std::mutex> lock(stats_mtx_);
    for (int i = 0; i < n_ids; ++i) {
        int e = ids[i];
        if (e < 0 || e >= n_expert_) { out[i] = 0; continue; }
        int key = il * n_expert_ + e;
        if (in_vram_[key]) out[i] = 1;       // VRAM Hit
        else if (in_ram_[key]) out[i] = 2;   // RAM Hit
        else out[i] = 0;                     // SSD Miss
    }
}

uint64_t ThreeTierExpertSource::expert_bytes(int il) const {
    if (il < 0 || il >= n_layer_ || !layers_[il].bound) return 0;
    const LayerExperts & L = layers_[il];
    size_t bytes = 0;
    for (int p = 0; p < MoeRecipe::max_exps; ++p) {
        bytes += (size_t) L.proj[p].nb2;
    }
    return bytes;
}

IExpertSource::Stats ThreeTierExpertSource::stats() const {
    std::lock_guard<std::mutex> lock(stats_mtx_);
    return base_stats_;
}

ThreeTierStats ThreeTierExpertSource::tier_stats() const {
    std::lock_guard<std::mutex> lock(stats_mtx_);
    return tier_stats_;
}

} // namespace bmoe
