// Minimize Quantization Output Error with Bias Compensation (arXiv:2404.01892, manifest id 53, Bucket 2):
// Proving test for activation-weighted bias compensation (Sec. 3).

#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Bias Compensation Quantization (arXiv:2404.01892, id 53)...\n";

    std::vector<float> w = {0.50f, 0.50f, 0.50f, 0.95f};
    std::vector<float> mean_x = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> q_w;

    // 1. Default-off check
    {
        BiasCompQuantConfig off_cfg;
        assert(QuantizationKernel::compute_bias_compensation(w, mean_x, off_cfg, q_w) == 0.0f);
        assert(q_w.empty());
    }

    // 2. Enabled: compensated output q_w . mean_x + delta_b == w . mean_x exactly
    BiasCompQuantConfig cfg;
    cfg.enabled = true;
    cfg.bits = 3;
    float delta_b = QuantizationKernel::compute_bias_compensation(w, mean_x, cfg, q_w);

    float exact_y = 0.0f, quant_y = 0.0f;
    for (size_t i = 0; i < w.size(); ++i) {
        exact_y += w[i] * mean_x[i];
        quant_y += q_w[i] * mean_x[i];
    }
    assert(std::fabs((quant_y + delta_b) - exact_y) < 1e-5f);

    std::cout << "[PASS] Bias Compensation Quantization (arXiv:2404.01892, id 53) passed!\n";
    return 0;
}
