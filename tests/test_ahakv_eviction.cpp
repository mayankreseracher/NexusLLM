// AhaKV (arXiv:2506.03762, manifest id 28, Bucket 1):
// Proving test for adaptive holistic attention-driven KV eviction (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] AhaKV (arXiv:2506.03762, id 28) Holistic Eviction...\n";

    // Token 0 and Token 9 have equal raw attention (1.0), but Token 9 is recent
    std::vector<float> scores(10, 0.1f);
    scores[0] = 1.0f;
    scores[9] = 1.0f;

    // 1. Default-off check
    {
        AhaKVConfig off_cfg;
        assert(ahakv_select_retained(scores, off_cfg).empty());
    }

    // 2. Enabled: budget=1 -> recency decay selects token 9 over token 0
    AhaKVConfig cfg;
    cfg.enabled = true;
    cfg.budget = 1;
    cfg.recency_decay = 0.8f;
    auto retained = ahakv_select_retained(scores, cfg);
    assert((retained == std::vector<size_t>{9}));

    std::cout << "[PASS] AhaKV (arXiv:2506.03762, id 28) passed!\n";
    return 0;
}
