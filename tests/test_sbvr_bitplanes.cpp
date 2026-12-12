// SBVR BitVector Quantization (arXiv:2509.18172, manifest id 63, Bucket 2):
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
    std::cout << "[Test] SBVR BitVector Quantization (arXiv:2509.18172, id 63)..." << std::endl;

    std::vector<float> w = {0.1f, -0.4f, 0.9f, -1.7f, 0.33f, 2.4f, -0.8f, 0.05f};
    SbvrConfig cfg; cfg.enabled = true; cfg.bits = 8;
    auto planes = sbvr_bitplanes(w, cfg);
    assert(planes.size() == 8 && planes[0].size() == w.size());
    float max_abs = 0.0f;
    for (float v : w) max_abs = std::max(max_abs, std::fabs(v));
    const float scale = max_abs / 127.0f;
    for (size_t i = 0; i < w.size(); ++i) {
        int code = 0;
        for (int b = 0; b < 8; ++b) code += planes[static_cast<size_t>(b)][i] << b;
        int q = static_cast<int>(std::round(w[i] / scale));
        assert(code == q + 128);
    }
    SbvrConfig off;
    assert(sbvr_bitplanes(w, off).empty());

    std::cout << "[PASS] SBVR BitVector Quantization (arXiv:2509.18172, id 63) passed!" << std::endl;
    return 0;
}
