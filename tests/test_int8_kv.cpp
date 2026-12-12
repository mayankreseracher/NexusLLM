// GPU-Accelerated INT8 Quantization for KV Cache (arXiv:2601.04719, manifest id 21, Bucket 1):
// Proving test for per-token symmetric INT8 KV quantization & dequantization (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] INT8 KV Quantization (arXiv:2601.04719, id 21)...\n";

    std::vector<float> kv = {1.0f, -0.5f, 0.25f, -0.875f};

    // 1. Default-off check
    {
        Int8KVConfig off_cfg;
        assert(int8_kv_quantize_dequantize(kv, off_cfg).empty());
    }

    // 2. Enabled: max error <= scale / 2 = (1/127)/2 < 0.005
    Int8KVConfig cfg;
    cfg.enabled = true;
    auto rec = int8_kv_quantize_dequantize(kv, cfg);
    assert(rec.size() == kv.size());
    for (size_t i = 0; i < kv.size(); ++i) {
        assert(std::fabs(rec[i] - kv[i]) < 0.01f);
    }

    std::cout << "[PASS] INT8 KV Quantization (arXiv:2601.04719, id 21) passed!\n";
    return 0;
}
