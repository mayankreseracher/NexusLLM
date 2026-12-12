// KV Cache is 1 Bit Per Channel / Coupled Quantization (arXiv:2405.03917, manifest id 14, Bucket 1):
// Proving test for 1-bit per channel coupled group quantization (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Coupled Quantization (arXiv:2405.03917, id 14) 1-Bit KV...\n";

    std::vector<float> kv = {1.2f, -0.8f, 1.0f, -1.0f};

    // 1. Default-off check
    {
        CoupledQuantConfig off_cfg;
        assert(coupled_quantize_1bit_dequant(kv, off_cfg).empty());
    }

    // 2. Enabled: mean(|kv|) = 1.0 -> dequantized values are {+1.0, -1.0, +1.0, -1.0}
    CoupledQuantConfig cfg;
    cfg.enabled = true;
    cfg.group_size = 4;
    auto rec = coupled_quantize_1bit_dequant(kv, cfg);
    assert(rec.size() == 4);
    assert(std::fabs(rec[0] - 1.0f) < 1e-5f);
    assert(std::fabs(rec[1] + 1.0f) < 1e-5f);
    assert(std::fabs(rec[2] - 1.0f) < 1e-5f);
    assert(std::fabs(rec[3] + 1.0f) < 1e-5f);

    std::cout << "[PASS] Coupled Quantization (arXiv:2405.03917, id 14) passed!\n";
    return 0;
}
