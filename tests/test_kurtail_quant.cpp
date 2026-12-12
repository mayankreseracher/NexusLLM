// KurTail (arXiv:2503.01483, manifest id 69, Bucket 2):
// Proving test for kurtosis-guided outlier clipping in low-bit quantization (Sec. 3).

#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] KurTail (arXiv:2503.01483, id 69) Kurtosis Quantization...\n";

    // Heavy-tailed vector: 15 normal-range values + 1 outlier
    std::vector<float> x(16, 0.2f);
    for (size_t i = 0; i < 15; ++i) x[i] = (i % 2 == 0) ? 0.25f : -0.25f;
    x[15] = 4.0f;

    // 1. Default-off check
    assert(QuantizationKernel::kurtail_quantize(x).empty());

    // 2. Kurtosis must exceed threshold (3.5)
    float kurt = QuantizationKernel::compute_kurtosis(x);
    assert(kurt > 3.5f);

    // 3. KurTail clipping achieves lower MSE on the 15 inliers than unclipped max-abs 4-bit
    KurTailConfig cfg;
    cfg.enabled = true;
    cfg.bits = 4;
    cfg.kurtosis_threshold = 3.5f;
    cfg.clip_ratio = 0.25f; // clip_max = 1.0 -> scale = 1/7 = 0.143 (inliers ~ 0.25 well-resolved)

    auto q_kt = QuantizationKernel::kurtail_quantize(x, cfg);
    assert(q_kt.size() == 16);

    // Unclipped scale = 4.0 / 7 = 0.571 -> inliers (+/-0.25) round to 0.0!
    float inlier_err_kt = 0.0f;
    for (size_t i = 0; i < 15; ++i) {
        float d = x[i] - q_kt[i];
        inlier_err_kt += d * d;
    }
    float inlier_err_unclipped = 15.0f * (0.25f * 0.25f); // 0.9375
    std::cout << "  Kurtosis=" << kurt << ", Inlier MSE KurTail=" << inlier_err_kt
              << " vs Unclipped=" << inlier_err_unclipped << "\n";
    assert(inlier_err_kt < inlier_err_unclipped);

    std::cout << "[PASS] KurTail (arXiv:2503.01483, id 69) passed!\n";
    return 0;
}
