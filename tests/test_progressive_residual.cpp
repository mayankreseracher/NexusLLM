// Progressive Residual-Sign Quantization (arXiv:2611.31089, manifest id 60, Bucket 2):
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
    std::cout << "[Test] Progressive Residual-Sign Quantization (arXiv:2611.31089, id 60)..." << std::endl;

    std::vector<float> w = {0.1f, -0.4f, 0.9f, -1.7f, 0.33f, 2.4f, -0.8f, 0.05f, 1.2f, -0.2f};
    ProgressiveResidualConfig one; one.enabled = true; one.stages = 1;
    ProgressiveResidualConfig four; four.enabled = true; four.stages = 4;
    auto a1 = progressive_residual_sign_quantize(w, one);
    auto a4 = progressive_residual_sign_quantize(w, four);
    assert(mse_of(a4, w) < mse_of(a1, w));
    ProgressiveResidualConfig off;
    assert(progressive_residual_sign_quantize(w, off) == w);

    std::cout << "[PASS] Progressive Residual-Sign Quantization (arXiv:2611.31089, id 60) passed!" << std::endl;
    return 0;
}
