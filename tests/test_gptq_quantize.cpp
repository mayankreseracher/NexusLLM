// GPTQ (arXiv:2210.17323, manifest id 46, Bucket 2):
// Proving test for Optimal Brain Quantization with Hessian-inverse error compensation (Alg. 1, Sec. 3).

#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

static double hessian_loss(const std::vector<float>& w, const std::vector<float>& q, const std::vector<float>& H) {
    const size_t n = w.size();
    double loss = 0.0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            loss += static_cast<double>(w[i] - q[i]) * static_cast<double>(H[i * n + j]) * static_cast<double>(w[j] - q[j]);
        }
    }
    return loss;
}

int main() {
    std::cout << "[Test] GPTQ (arXiv:2210.17323, id 46) Error Compensation...\n";

    // Correlated 4-element weight row and Hessian H = 2 * X^T X
    std::vector<float> w = {0.50f, -0.41f, 0.27f, 0.95f};
    std::vector<float> H = {
        10.0f,  8.0f,  6.0f,  4.0f,
         8.0f, 10.0f,  7.0f,  5.0f,
         6.0f,  7.0f, 10.0f,  6.0f,
         4.0f,  5.0f,  6.0f, 10.0f
    };

    // 1. Default-off check
    {
        auto off_q = QuantizationKernel::gptq_quantize_row(w, H);
        assert(off_q.empty());
    }

    // 2. Compare GPTQ (3-bit) vs naive Round-To-Nearest (RTN)
    GptqConfig cfg;
    cfg.enabled = true;
    cfg.bits = 3;
    cfg.damp_percent = 0.01f;

    auto q_gptq = QuantizationKernel::gptq_quantize_row(w, H, cfg);
    assert(q_gptq.size() == 4);

    // Naive RTN with same 3-bit grid
    const float scale = 0.95f / 3.0f;
    std::vector<float> q_rtn(4);
    for (size_t i = 0; i < 4; ++i) {
        float q = std::round(w[i] / scale);
        q = std::max(-3.0f, std::min(3.0f, q));
        q_rtn[i] = q * scale;
    }

    double loss_gptq = hessian_loss(w, q_gptq, H);
    double loss_rtn = hessian_loss(w, q_rtn, H);
    std::cout << "  GPTQ Hessian loss: " << loss_gptq << " vs RTN loss: " << loss_rtn << "\n";
    assert(loss_gptq < loss_rtn);

    std::cout << "[PASS] GPTQ (arXiv:2210.17323, id 46) passed!\n";
    return 0;
}
