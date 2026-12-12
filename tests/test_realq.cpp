// Test: REAL-Q (arXiv:2609.00049, manifest id 55, Bucket 2)
#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    using namespace nexus;

    RealQConfig off_cfg;
    assert(!off_cfg.enabled);
    assert(realq_optimize_scale({0.1f, -0.2f, 0.3f}, off_cfg) == 0.0f);

    RealQConfig cfg;
    cfg.enabled = true;
    cfg.bits = 4;
    cfg.lr = 0.05f;
    cfg.steps = 20;

    std::vector<float> w = {0.12f, -0.35f, 0.48f, -0.19f, 0.95f};
    float scale = realq_optimize_scale(w, cfg);
    assert(std::isfinite(scale) && scale > 0.0f);

    // Optimized scale must not be worse (MSE) than the max-abs init scale (bits=4, qmax=7).
    auto mse_at = [&](float s) {
        double err = 0.0;
        for (float v : w) {
            float q = std::max(-7.0f, std::min(7.0f, std::round(v / s)));
            double d = static_cast<double>(q * s - v);
            err += d * d;
        }
        return err / static_cast<double>(w.size());
    };
    const float init_scale = 0.95f / 7.0f;
    assert(mse_at(scale) <= mse_at(init_scale) + 1e-12);

    std::cout << "[PASS] REAL-Q (arXiv:2609.00049, id 55) passed!\n";
    return 0;
}
