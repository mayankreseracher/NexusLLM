// EVICPRESS (arXiv:2512.14946, manifest id 34, Bucket 1):
// Proving test for joint KV-cache compression and eviction within a bit budget (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <numeric>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] EVICPRESS (arXiv:2512.14946, id 34) Joint Compression+Eviction...\n";

    std::vector<float> importance = {0.1f, 0.9f, 0.5f, 0.05f};

    // 1. Default-off check
    {
        EvicPressConfig off_cfg;
        assert(evicpress_joint_allocate(importance, off_cfg).empty());
    }

    // 2. Enabled: budget=28 bits -> token 1 upgraded to 16-bit, others 4-bit
    EvicPressConfig cfg;
    cfg.enabled = true;
    cfg.memory_budget_bits = 28;

    auto bits = evicpress_joint_allocate(importance, cfg);
    assert(bits.size() == 4);
    assert(bits[1] == 16);
    assert(bits[2] == 4);
    assert(std::accumulate(bits.begin(), bits.end(), 0) <= 28);

    // 3. Tight budget=8 bits -> only top-2 (1, 2) kept at 4-bit, (0, 3) evicted (0-bit)
    cfg.memory_budget_bits = 8;
    auto bits_tight = evicpress_joint_allocate(importance, cfg);
    assert(bits_tight[1] == 4 && bits_tight[2] == 4);
    assert(bits_tight[0] == 0 && bits_tight[3] == 0);

    std::cout << "[PASS] EVICPRESS (arXiv:2512.14946, id 34) passed!\n";
    return 0;
}
