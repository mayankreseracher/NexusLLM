// VisCache (arXiv:2608.24063, manifest id 26, Bucket 1):
// Proving test for modality-aware visual KV cache pruning (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] VisCache (arXiv:2608.24063, id 26) Visual KV Pruning...\n";

    // Tokens 0..3 are visual, tokens 4..5 are text
    std::vector<bool> is_vis = {true, true, true, true, false, false};
    std::vector<float> scores = {0.1f, 0.9f, 0.2f, 0.3f, 0.5f, 0.5f};

    // 1. Default-off check
    {
        VisCacheConfig off_cfg;
        assert(viscache_prune_visual_tokens(is_vis, scores, off_cfg).empty());
    }

    // 2. Enabled: keep_ratio=0.25 -> keeps top-1 visual {1} + all text {4, 5}
    VisCacheConfig cfg;
    cfg.enabled = true;
    cfg.visual_keep_ratio = 0.25f;
    auto kept = viscache_prune_visual_tokens(is_vis, scores, cfg);
    assert((kept == std::vector<size_t>{1, 4, 5}));

    std::cout << "[PASS] VisCache (arXiv:2608.24063, id 26) passed!\n";
    return 0;
}
