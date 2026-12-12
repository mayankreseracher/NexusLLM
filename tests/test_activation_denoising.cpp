// Activation Denoising (arXiv:2610.07522, manifest id 65, Bucket 2):
// Proving test for the core mechanism in quantization.cpp.

#include "quantization.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

static double mse_of(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { double d = (double)a[i] - (double)b[i]; e += d * d; }
    return e / (double)a.size();
}

int main() {
    std::cout << "[Test] Activation Denoising (arXiv:2610.07522, id 65)..." << std::endl;

    std::vector<float> x = {0.05f, -0.05f, 1.0f, -2.0f};
    ActivationDenoiseConfig cfg; cfg.enabled = true; cfg.noise_sigma = 0.1f;
    auto y = activation_denoise(x, cfg);
    assert(y[0] == 0.0f && y[1] == 0.0f);
    assert(std::fabs(y[2] - 0.9f) < 1e-6f && std::fabs(y[3] + 1.9f) < 1e-6f);
    ActivationDenoiseConfig off;
    assert(activation_denoise(x, off) == x);

    std::cout << "[PASS] Activation Denoising (arXiv:2610.07522, id 65) passed!" << std::endl;
    return 0;
}
