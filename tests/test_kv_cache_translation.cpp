// Test: KV Cache Translation across Heterogeneous Large Language Models (arXiv:2607.28979, manifest id 13, Bucket 1)
#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    using namespace nexus;

    KVCacheTranslationConfig off_cfg;
    assert(!off_cfg.enabled);
    assert(translate_kv_cache_linear({1.0f, 2.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, off_cfg).empty());

    KVCacheTranslationConfig cfg;
    cfg.enabled = true;
    cfg.src_dim = 3;
    cfg.dst_dim = 2;

    // 2 tokens of dim 3
    std::vector<float> src_kv = {
        1.0f, 2.0f, 3.0f,
        -1.0f, 0.5f, 2.0f
    };
    // 2x3 projection matrix
    std::vector<float> proj = {
        1.0f, 0.0f, -1.0f,
        0.5f, 2.0f, 0.0f
    };

    auto dst = translate_kv_cache_linear(src_kv, proj, cfg);
    assert(dst.size() == 4);
    assert(std::fabs(dst[0] - (-2.0f)) < 1e-5f);
    assert(std::fabs(dst[1] - 4.5f) < 1e-5f);
    assert(std::fabs(dst[2] - (-3.0f)) < 1e-5f);
    assert(std::fabs(dst[3] - 0.5f) < 1e-5f);

    std::cout << "[PASS] KV Cache Translation (arXiv:2607.28979, id 13) passed!\n";
    return 0;
}
