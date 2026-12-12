// ButterflyQuant (arXiv:2509.09679, manifest id 57, Bucket 2):
// Proving test for orthogonal butterfly transform + low-bit quantization (Sec. 3).

#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] ButterflyQuant (arXiv:2509.09679, id 57) Butterfly Transform...\n";

    std::vector<float> x = {16.0f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f};

    // 1. Default-off check
    {
        ButterflyQuantConfig off_cfg;
        assert(QuantizationKernel::butterfly_quantize(x, off_cfg).empty());
    }

    // 2. Enabled: norm preserved & peak outlier suppressed by butterfly network
    ButterflyQuantConfig cfg;
    cfg.enabled = true;
    cfg.bits = 4;

    auto y = QuantizationKernel::butterfly_transform(x, cfg);
    assert(y.size() == 8);

    double norm_x = 0.0, norm_y = 0.0;
    float max_y = 0.0f;
    for (size_t i = 0; i < 8; ++i) {
        norm_x += x[i] * x[i];
        norm_y += y[i] * y[i];
        max_y = std::max(max_y, std::fabs(y[i]));
    }
    assert(std::fabs(norm_x - norm_y) < 1e-3);
    assert(max_y < 16.0f * 0.5f);

    auto q_y = QuantizationKernel::butterfly_quantize(x, cfg);
    assert(q_y.size() == 8);

    std::cout << "[PASS] ButterflyQuant (arXiv:2509.09679, id 57) passed!\n";
    return 0;
}
