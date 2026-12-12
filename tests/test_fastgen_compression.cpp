// Model Tells You What to Discard / FastGen (arXiv:2310.01801, manifest id 35, Bucket 1):
// Proving test for hybrid sink + heavy-hitter + recent-window KV compression (Sec. 3).

#include "paged_cache.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] FastGen (arXiv:2310.01801, id 35) Hybrid Compression...\n";

    std::vector<float> scores(64, 0.1f);
    scores[20] = 5.0f;
    scores[25] = 4.0f;

    // 1. Default-off check
    {
        FastGenConfig off_cfg;
        assert(fastgen_select_indices(scores, off_cfg).empty());
    }

    // 2. Enabled: 4 sink + 2 heavy + 8 recent = 14 tokens
    FastGenConfig cfg;
    cfg.enabled = true;
    cfg.special_budget = 4;
    cfg.heavy_budget = 2;
    cfg.recent_budget = 8;

    auto idx = fastgen_select_indices(scores, cfg);
    assert(idx.size() == 14);
    assert(std::find(idx.begin(), idx.end(), size_t{0}) != idx.end());
    assert(std::find(idx.begin(), idx.end(), size_t{20}) != idx.end());
    assert(std::find(idx.begin(), idx.end(), size_t{25}) != idx.end());
    assert(std::find(idx.begin(), idx.end(), size_t{63}) != idx.end());

    std::cout << "[PASS] FastGen (arXiv:2310.01801, id 35) passed!\n";
    return 0;
}
