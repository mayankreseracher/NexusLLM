// SpinQuant (arXiv:2405.16406, manifest id 70, Bucket 2):
// Proving test for learned orthogonal rotation minimizing 4-bit quantization MSE (Sec. 3).

#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

static float quant_mse_4bit(const std::vector<float>& y) {
    float m = 1e-8f;
    for (float v : y) m = std::max(m, std::fabs(v));
    const float scale = m / 7.0f;
    float mse = 0.0f;
    for (float v : y) {
        float q = std::round(v / scale);
        q = std::max(-7.0f, std::min(7.0f, q)) * scale;
        float d = v - q;
        mse += d * d;
    }
    return mse;
}

int main() {
    std::cout << "[Test] SpinQuant (arXiv:2405.16406, id 70) Learned Rotation...\n";

    std::vector<float> x = {10.0f, 0.3f, 0.2f, 0.1f};

    // 1. Default-off check
    assert(QuantizationKernel::spinquant_optimize_rotation(x).empty());

    // 2. Enabled SpinQuant
    SpinQuantConfig cfg;
    cfg.enabled = true;
    cfg.bits = 4;
    cfg.steps = 20;
    cfg.lr = 0.2f;

    auto R = QuantizationKernel::spinquant_optimize_rotation(x, cfg);
    assert(R.size() == 16);

    // Verify orthogonality R * R^T == I
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            float dot = 0.0f;
            for (size_t k = 0; k < 4; ++k) dot += R[i * 4 + k] * R[j * 4 + k];
            assert(std::fabs(dot - (i == j ? 1.0f : 0.0f)) < 1e-4f);
        }
    }

    std::vector<float> y(4, 0.0f);
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) y[i] += R[i * 4 + j] * x[j];
    }

    float mse_before = quant_mse_4bit(x);
    float mse_after = quant_mse_4bit(y);
    std::cout << "  4-bit MSE before=" << mse_before << ", after=" << mse_after << "\n";
    assert(mse_after < mse_before);

    std::cout << "[PASS] SpinQuant (arXiv:2405.16406, id 70) passed!\n";
    return 0;
}
