// MosaicQuant (arXiv:2606.15652, manifest id 64, Bucket 2):
// Proving test for inlier-outlier disaggregation in 4-bit quantization (Sec. 3).

#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] MosaicQuant (arXiv:2606.15652, id 64) Inlier-Outlier...\n";

    std::vector<float> x(10, 0.25f);
    for (size_t i = 0; i < 9; ++i) x[i] = (i % 2 == 0) ? 0.25f : -0.25f;
    x[9] = 20.0f; // 10% outlier

    // 1. Default-off check
    {
        MosaicQuantConfig off_cfg;
        assert(QuantizationKernel::mosaic_quantize(x, off_cfg).empty());
    }

    // 2. Enabled: outlier_ratio=0.1 -> x[9] exact, inliers quantized with tight scale=0.25/7
    MosaicQuantConfig cfg;
    cfg.enabled = true;
    cfg.bits = 4;
    cfg.outlier_ratio = 0.1f;
    auto q = QuantizationKernel::mosaic_quantize(x, cfg);
    assert(q.size() == 10);
    assert(q[9] == 20.0f);
    for (size_t i = 0; i < 9; ++i) {
        assert(std::fabs(q[i] - x[i]) < 1e-5f);
    }

    std::cout << "[PASS] MosaicQuant (arXiv:2606.15652, id 64) passed!\n";
    return 0;
}
