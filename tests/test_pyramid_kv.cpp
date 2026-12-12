// PyramidKV (arXiv:2406.02069, manifest id 27, Bucket 1):
// Proving test for pyramidal layer-wise KV cache budget allocation (Sec. 3.2).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <numeric>

using namespace nexus;

int main() {
    std::cout << "[Test] PyramidKV (arXiv:2406.02069, id 27) Budget Allocation...\n";

    // 1. Default-off check
    {
        PyramidKVConfig off_cfg;
        assert(compute_pyramid_kv_budgets(off_cfg).empty());
    }

    // 2. Enabled: 8 layers, base_budget=64, beta=3.0
    PyramidKVConfig cfg;
    cfg.enabled = true;
    cfg.num_layers = 8;
    cfg.base_budget = 64;
    cfg.beta = 3.0f;

    auto budgets = compute_pyramid_kv_budgets(cfg);
    assert(budgets.size() == 8);
    assert(budgets[0] > budgets[3]);
    assert(budgets[3] > budgets[7]);

    size_t total = std::accumulate(budgets.begin(), budgets.end(), size_t{0});
    assert(total == 8 * 64);

    std::cout << "  Budgets: L0=" << budgets[0] << ", L3=" << budgets[3] << ", L7=" << budgets[7]
              << " (total=" << total << ")\n";
    std::cout << "[PASS] PyramidKV (arXiv:2406.02069, id 27) passed!\n";
    return 0;
}
