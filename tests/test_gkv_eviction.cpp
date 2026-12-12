// G-KV (arXiv:2512.00504, manifest id 40, Bucket 1):
// Proving test for decoding-time KV cache eviction with global-attention EMA scoring (Sec. 3).

#include "paged_cache.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] G-KV (arXiv:2512.00504, id 40) Global Attention Eviction...\n";

    // 1. Default-off check
    {
        GKVTracker off_tracker;
        off_tracker.update_step({1.0f, 0.1f, 0.1f});
        assert(off_tracker.select_retained().empty());
    }

    // 2. Enabled: token 1 has sustained global attention across 3 steps; token 3 has only 1 transient spike
    GKVConfig cfg;
    cfg.enabled = true;
    cfg.budget = 1;
    cfg.ema_alpha = 0.3f;
    GKVTracker tracker(cfg);

    tracker.update_step({0.1f, 0.8f, 0.1f, 0.9f});
    tracker.update_step({0.1f, 0.8f, 0.1f, 0.0f});
    tracker.update_step({0.1f, 0.8f, 0.1f, 0.0f});

    auto retained = tracker.select_retained();
    assert(retained.size() == 1);
    assert(retained[0] == 1);

    std::cout << "[PASS] G-KV (arXiv:2512.00504, id 40) passed!\n";
    return 0;
}
