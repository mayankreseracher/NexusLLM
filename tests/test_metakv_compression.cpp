// MetaKV (arXiv:2609.07966, manifest id 44, Bucket 1):
// Proving test for adaptive KV cache compression under strict memory constraints (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] MetaKV (arXiv:2609.07966, id 44) Adaptive Compression...\n";

    std::vector<float> scores = {0.01f, 0.01f, 0.1f, 0.9f, 0.2f, 0.8f};

    // 1. Default-off check
    {
        MetaKVConfig off_cfg;
        assert(metakv_adaptive_compress(scores, off_cfg).empty());
    }

    // 2. Enabled: budget=4, sink=2 -> preserves {0, 1} + top-2 {3, 5}
    MetaKVConfig cfg;
    cfg.enabled = true;
    cfg.memory_budget_tokens = 4;
    cfg.sink_tokens = 2;
    auto kept = metakv_adaptive_compress(scores, cfg);
    assert((kept == std::vector<size_t>{0, 1, 3, 5}));

    std::cout << "[PASS] MetaKV (arXiv:2609.07966, id 44) passed!\n";
    return 0;
}
