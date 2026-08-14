#include "bmoe/three_tier_source.h"
#include <iostream>
#include <vector>
#include <cassert>

using namespace bmoe;

int main() {
    std::cout << "[TEST] ThreeTierExpertSource verification..." << std::endl;

    ThreeTierExpertSource source;
    std::vector<std::string> shards = {};
    std::vector<LayerExperts> layers(2);
    layers[0].bound = true;
    layers[1].bound = true;

    // Simulated init without shards
    bool ok = source.init(shards, 8, 2, 2, layers, 512 * 1024 * 1024, 1024 * 1024 * 1024, 2, false, CachePolicyMode::TinyLFU_Pinned);
    assert(ok);

    int32_t ids[2] = {1, 3};

    // Step 1: Cold miss (SSD L3)
    source.load_layer(0, ids, 2);
    auto t1 = source.tier_stats();
    assert(t1.ssd_misses == 2);
    assert(t1.vram_hits == 0);
    assert(t1.ram_hits == 0);

    // Step 2: Second touch (VRAM L1 Hit)
    source.load_layer(0, ids, 2);
    auto t2 = source.tier_stats();
    assert(t2.vram_hits == 2);
    assert(t2.ssd_misses == 2);

    // Step 3: Residency query
    uint8_t residency[2] = {0, 0};
    source.query_residency(0, ids, 2, residency);
    assert(residency[0] == 1); // VRAM Hit
    assert(residency[1] == 1); // VRAM Hit

    std::cout << "[PASS] ThreeTierExpertSource verification passed cleanly!" << std::endl;
    return 0;
}
