// AnTKV (arXiv:2506.19505, manifest id 23, Bucket 1):
// Proving test for anchor-token-aware KV quantization (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] AnTKV (arXiv:2506.19505, id 23) Anchor Quantization...\n";

    // Token 0 is high-norm anchor {10.0, 2.0}; Token 1 is normal {1.2, -0.8}
    std::vector<float> kv = {10.0f, 2.0f, 1.2f, -0.8f};

    // 1. Default-off check
    {
        AnTKVConfig off_cfg;
        assert(antkv_quantize_with_anchors(kv, 2, off_cfg).empty());
    }

    // 2. Enabled: Token 0 preserved exactly in FP32; Token 1 1-bit quantized to {1.0, -1.0}
    AnTKVConfig cfg;
    cfg.enabled = true;
    cfg.num_anchor_tokens = 1;
    auto rec = antkv_quantize_with_anchors(kv, 2, cfg);
    assert(rec.size() == 4);
    assert(rec[0] == 10.0f && rec[1] == 2.0f);
    assert(std::fabs(rec[2] - 1.0f) < 1e-5f && std::fabs(rec[3] + 1.0f) < 1e-5f);

    std::cout << "[PASS] AnTKV (arXiv:2506.19505, id 23) passed!\n";
    return 0;
}
