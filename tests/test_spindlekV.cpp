// SpindleKV (arXiv:2507.06517, manifest id 36, Bucket 1):
// Proving test for spindle-shaped layer-wise KV budget allocation (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <numeric>

using namespace nexus;

int main() {
    std::cout << "[Test] SpindleKV (arXiv:2507.06517, id 36) Spindle Allocation...\n";

    // 1. Default-off check
    {
        SpindleKVConfig off_cfg;
        assert(spindlekV_allocate_budgets(off_cfg).empty());
    }

    // 2. Enabled: 9 layers, base_budget=64 -> middle layer (4) > endpoints (0, 8)
    SpindleKVConfig cfg;
    cfg.enabled = true;
    cfg.num_layers = 9;
    cfg.base_budget = 64;
    cfg.spindle_peak_ratio = 2.0f;

    auto budgets = spindlekV_allocate_budgets(cfg);
    assert(budgets.size() == 9);
    assert(budgets[4] > budgets[0]);
    assert(budgets[4] > budgets[8]);
    assert(std::accumulate(budgets.begin(), budgets.end(), size_t{0}) == 9 * 64);

    std::cout << "[PASS] SpindleKV (arXiv:2507.06517, id 36) passed!\n";
    return 0;
}
