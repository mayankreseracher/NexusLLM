// FP4 Quantization (arXiv:2501.17116, manifest id 54, Bucket 2):
// Proving test for block-scaled E2M1 FP4 quantization & dequantization (Sec. 3).

#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] FP4 E2M1 Quantization (arXiv:2501.17116, id 54)...\n";

    // Values that lie exactly on E2M1 grid {6, 4, -3, 1.5, -0.5, 0}
    std::vector<float> x = {6.0f, 4.0f, -3.0f, 1.5f, -0.5f, 0.0f};

    // 1. Default-off check
    {
        FP4Config off_cfg;
        assert(QuantizationKernel::fp4_e2m1_quantize(x, off_cfg).empty());
    }

    // 2. Enabled: exact E2M1 reconstruction
    FP4Config cfg;
    cfg.enabled = true;
    cfg.block_size = 6;
    auto rec = QuantizationKernel::fp4_e2m1_quantize(x, cfg);
    assert(rec.size() == 6);
    for (size_t i = 0; i < 6; ++i) {
        assert(std::fabs(rec[i] - x[i]) < 1e-5f);
    }

    std::cout << "[PASS] FP4 E2M1 Quantization (arXiv:2501.17116, id 54) passed!\n";
    return 0;
}
