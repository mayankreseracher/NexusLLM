// Economical Context-Augmented KV Reuse (arXiv:2503.14647, manifest id 37, Bucket 1):
// Proving test for selective boundary-token recomputation (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Economical KV Reuse (arXiv:2503.14647, id 37)...\n";

    std::vector<float> deviations = {0.01f, 0.02f, 0.95f, 0.01f, 0.85f};

    // 1. Default-off check
    {
        EconomicalKVReuseConfig off_cfg;
        assert(select_recompute_boundary_tokens(deviations, off_cfg).empty());
    }

    // 2. Enabled: budget=0.4 -> selects top-2 boundary tokens {2, 4}
    EconomicalKVReuseConfig cfg;
    cfg.enabled = true;
    cfg.recompute_budget_ratio = 0.4f;
    auto sel = select_recompute_boundary_tokens(deviations, cfg);
    assert((sel == std::vector<size_t>{2, 4}));

    std::cout << "[PASS] Economical KV Reuse (arXiv:2503.14647, id 37) passed!\n";
    return 0;
}
