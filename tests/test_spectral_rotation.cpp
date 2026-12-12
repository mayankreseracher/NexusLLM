// Influence-Inspired Spectral Rotations (arXiv:2605.25203, manifest id 67, Bucket 2):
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
    std::cout << "[Test] Influence-Inspired Spectral Rotations (arXiv:2605.25203, id 67)..." << std::endl;

    std::vector<float> w = {8.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    SpectralRotationConfig cfg; cfg.enabled = true; cfg.bits = 2;
    auto q = spectral_rotation_quantize(w, cfg);
    float peak = 0.0f;
    for (float v : q) { assert(std::isfinite(v)); peak = std::max(peak, std::fabs(v)); }
    assert(peak < 8.0f && peak > 5.0f);
    SpectralRotationConfig off;
    assert(spectral_rotation_quantize(w, off) == w);

    std::cout << "[PASS] Influence-Inspired Spectral Rotations (arXiv:2605.25203, id 67) passed!" << std::endl;
    return 0;
}
