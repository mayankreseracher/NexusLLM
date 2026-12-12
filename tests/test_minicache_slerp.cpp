// MiniCache (arXiv:2405.14366, manifest id 11, Bucket 1):
// Proving test for depth-dimension KV cache merging via SLERP (Sec. 3.1).

#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] MiniCache (arXiv:2405.14366, id 11) SLERP Merge...\n";

    std::vector<float> a = {3.0f, 0.0f, 0.0f, 0.0f}; // norm = 3
    std::vector<float> b = {0.0f, 5.0f, 0.0f, 0.0f}; // norm = 5, orthogonal to a

    // 1. Default-off check
    {
        MiniCacheConfig off_cfg;
        assert(minicache_slerp_merge(a, b, off_cfg).empty());
    }

    // 2. Enabled: SLERP midpoint at t=0.5 has norm = 4.0 and 45-degree direction (1/sqrt(2), 1/sqrt(2), 0, 0)
    MiniCacheConfig cfg;
    cfg.enabled = true;
    cfg.t = 0.5f;
    auto merged = minicache_slerp_merge(a, b, cfg);
    assert(merged.size() == 4);

    const float expected_comp = 4.0f / std::sqrt(2.0f);
    assert(std::fabs(merged[0] - expected_comp) < 1e-5f);
    assert(std::fabs(merged[1] - expected_comp) < 1e-5f);
    assert(std::fabs(merged[2]) < 1e-6f && std::fabs(merged[3]) < 1e-6f);

    std::cout << "[PASS] MiniCache (arXiv:2405.14366, id 11) passed!\n";
    return 0;
}
