// A^3: Attention-Aware Accurate KV Cache Fusion (arXiv:2511.17560, manifest id 10, Bucket 1):
// Proving test for attention-weighted KV cache fusion (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] A^3 (arXiv:2511.17560, id 10) KV Fusion...\n";

    std::vector<float> kv1 = {1.0f, 0.0f};
    std::vector<float> kv2 = {0.0f, 1.0f};

    // 1. Default-off check
    {
        A3FusionConfig off_cfg;
        assert(a3_fuse_kv_pair(kv1, kv2, 0.75f, 0.25f, off_cfg).empty());
    }

    // 2. Enabled: attn1=0.75, attn2=0.25 -> {0.75, 0.25}
    A3FusionConfig cfg;
    cfg.enabled = true;
    auto fused = a3_fuse_kv_pair(kv1, kv2, 0.75f, 0.25f, cfg);
    assert(fused.size() == 2);
    assert(std::fabs(fused[0] - 0.75f) < 1e-5f);
    assert(std::fabs(fused[1] - 0.25f) < 1e-5f);

    std::cout << "[PASS] A^3 (arXiv:2511.17560, id 10) passed!\n";
    return 0;
}
