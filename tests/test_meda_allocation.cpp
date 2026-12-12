// MEDA (arXiv:2502.17599, manifest id 41, Bucket 1):
// Proving test for entropy-proportional dynamic KV cache allocation (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <numeric>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] MEDA (arXiv:2502.17599, id 41) Entropy Allocation...\n";

    std::vector<float> entropies = {1.0f, 3.0f, 0.5f, 1.5f};

    // 1. Default-off check
    {
        MEDAConfig off_cfg;
        assert(meda_allocate_layer_budgets(entropies, off_cfg).empty());
    }

    // 2. Enabled: layer 1 (highest entropy=3.0) > layer 3 (1.5) > layer 0 (1.0) > layer 2 (0.5)
    MEDAConfig cfg;
    cfg.enabled = true;
    cfg.total_budget = 64;
    cfg.min_layer_budget = 4;

    auto budgets = meda_allocate_layer_budgets(entropies, cfg);
    assert(budgets.size() == 4);
    assert(budgets[1] > budgets[3]);
    assert(budgets[3] > budgets[0]);
    assert(budgets[0] > budgets[2]);
    assert(std::accumulate(budgets.begin(), budgets.end(), size_t{0}) == 64);

    std::cout << "[PASS] MEDA (arXiv:2502.17599, id 41) passed!\n";
    return 0;
}
