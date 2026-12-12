// WUSH (arXiv:2512.00956, manifest id 50, Bucket 2):
// Proving test for weighted/scaled Hadamard adaptive transform quantization (Sec. 3).

#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] WUSH (arXiv:2512.00956, id 50) Adaptive Transform...\n";

    std::vector<float> x = {10.0f, 0.1f, -0.1f, 0.1f};
    std::vector<float> diag_scales = {10.0f, 0.1f, 0.1f, 0.1f};
    std::vector<int8_t> signs = {1, -1, 1, -1};

    // 1. Default-off check
    {
        WushConfig off_cfg;
        assert(QuantizationKernel::wush_adaptive_quantize(x, diag_scales, signs, off_cfg).empty());
    }

    // 2. Enabled: WUSH reconstructs anisotropic channels accurately
    WushConfig cfg;
    cfg.enabled = true;
    cfg.bits = 4;
    auto rec = QuantizationKernel::wush_adaptive_quantize(x, diag_scales, signs, cfg);
    assert(rec.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        assert(std::fabs(rec[i] - x[i]) < 0.25f);
    }

    std::cout << "[PASS] WUSH (arXiv:2512.00956, id 50) passed!\n";
    return 0;
}
