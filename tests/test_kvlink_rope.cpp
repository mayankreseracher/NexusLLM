// KVLink (arXiv:2502.16002, manifest id 7, Bucket 1):
// Proving test for RoPE-repositioned KV cache reuse (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] KVLink (arXiv:2502.16002, id 7) RoPE Repositioning...\n";

    std::vector<float> k_raw = {1.0f, 0.5f, -0.3f, 0.8f};

    // 1. Default-off check
    {
        KVLinkConfig off_cfg;
        assert(kvlink_reposition_rope_key(k_raw, 10, off_cfg).empty());
    }

    // 2. Enabled: rotating by pos=3 then delta=7 equals rotating by pos=10 directly
    KVLinkConfig cfg;
    cfg.enabled = true;
    cfg.rope_base = 10000.0f;

    auto k_at_3 = kvlink_reposition_rope_key(k_raw, 3, cfg);
    auto k_3_plus_7 = kvlink_reposition_rope_key(k_at_3, 7, cfg);
    auto k_at_10 = kvlink_reposition_rope_key(k_raw, 10, cfg);

    assert(k_3_plus_7.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        assert(std::fabs(k_3_plus_7[i] - k_at_10[i]) < 1e-5f);
    }

    std::cout << "[PASS] KVLink (arXiv:2502.16002, id 7) passed!\n";
    return 0;
}
