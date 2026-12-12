// Sparse Attention across Multiple-context KV Cache (arXiv:2508.11661, manifest id 22, Bucket 1):
// Proving test for cross-context sparse KV selection (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Multi-Context Sparse Attention (arXiv:2508.11661, id 22)...\n";

    std::vector<float> q = {1.0f, 0.5f};
    std::vector<std::vector<float>> summaries = {
        {0.1f, 0.1f},
        {3.0f, 1.0f},
        {-2.0f, 0.0f},
        {2.0f, 0.5f}
    };

    // 1. Default-off check
    {
        MultiContextSparseConfig off_cfg;
        assert(select_relevant_contexts(q, summaries, off_cfg).empty());
    }

    // 2. Enabled: top-2 contexts -> {1, 3}
    MultiContextSparseConfig cfg;
    cfg.enabled = true;
    cfg.top_k_contexts = 2;
    auto sel = select_relevant_contexts(q, summaries, cfg);
    assert((sel == std::vector<size_t>{1, 3}));

    std::cout << "[PASS] Multi-Context Sparse Attention (arXiv:2508.11661, id 22) passed!\n";
    return 0;
}
