// InfiniGen (arXiv:2406.19707, manifest id 16, Bucket 1):
// Proving test for speculative partial-channel KV prefetching (Sec. 3).

#include "paged_cache.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] InfiniGen (arXiv:2406.19707, id 16) Speculative Prefetch...\n";

    const size_t seq_len = 16;
    const size_t head_dim = 8;
    std::vector<float> q = {5.0f, 4.0f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    std::vector<float> k_cache(seq_len * head_dim, 0.0f);
    // Token 7 and Token 12 align strongly with q's top channels (0, 1)
    k_cache[7 * head_dim + 0] = 3.0f;
    k_cache[12 * head_dim + 1] = 3.0f;

    // 1. Default-off check
    {
        InfiniGenConfig off_cfg;
        assert(infinigen_speculative_prefetch(q, k_cache, head_dim, off_cfg).empty());
    }

    // 2. Enabled: budget=2, skew_top_k_dims=2 -> must prefetch {7, 12}
    InfiniGenConfig cfg;
    cfg.enabled = true;
    cfg.skew_top_k_dims = 2;
    cfg.budget_tokens = 2;

    auto prefetched = infinigen_speculative_prefetch(q, k_cache, head_dim, cfg);
    assert(prefetched.size() == 2);
    assert(std::find(prefetched.begin(), prefetched.end(), size_t{7}) != prefetched.end());
    assert(std::find(prefetched.begin(), prefetched.end(), size_t{12}) != prefetched.end());

    std::cout << "[PASS] InfiniGen (arXiv:2406.19707, id 16) passed!\n";
    return 0;
}
