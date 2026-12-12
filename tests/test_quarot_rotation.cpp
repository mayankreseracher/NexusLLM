// QuaRot (arXiv:2404.00456, manifest id 47, Bucket 2):
// Proving test for outlier-free 4-bit inference via randomized Hadamard rotation (Sec. 2-3).

#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

static float naive_4bit_dot(const std::vector<float>& w, const std::vector<float>& x) {
    auto q_vec = [](const std::vector<float>& v, float& s) {
        float m = 0.0f;
        for (float val : v) m = std::max(m, std::fabs(val));
        s = m / 7.0f;
        std::vector<int> q(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            int qi = static_cast<int>(std::round(v[i] / s));
            q[i] = std::max(-7, std::min(7, qi));
        }
        return q;
    };
    float sw = 0.0f, sx = 0.0f;
    auto qw = q_vec(w, sw);
    auto qx = q_vec(x, sx);
    int64_t acc = 0;
    for (size_t i = 0; i < w.size(); ++i) acc += static_cast<int64_t>(qw[i]) * qx[i];
    return static_cast<float>(acc) * sw * sx;
}

int main() {
    std::cout << "[Test] QuaRot (arXiv:2404.00456, id 47) Hadamard Rotation...\n";

    const size_t n = 64;
    std::vector<float> w(n, 0.5f);
    std::vector<float> x(n, 0.5f);
    // Inject a 20x outlier in channel 0 of x
    x[0] = 20.0f;
    w[0] = 0.25f;

    std::vector<int8_t> signs(n);
    for (size_t i = 0; i < n; ++i) {
        signs[i] = ((i * 7 + 3) % 2 == 0) ? 1 : -1;
    }

    // 1. Default-off check
    {
        float off_val = QuantizationKernel::quarot_rotated_dot(w, x, signs);
        assert(off_val == 0.0f);
    }

    // 2. Exact FP32 dot product
    float exact_dot = 0.0f;
    for (size_t i = 0; i < n; ++i) exact_dot += w[i] * x[i];

    QuaRotConfig cfg;
    cfg.enabled = true;
    cfg.bits = 4;

    float quarot_dot = QuantizationKernel::quarot_rotated_dot(w, x, signs, cfg);
    float rtn_dot = naive_4bit_dot(w, x);

    float err_quarot = std::fabs(quarot_dot - exact_dot);
    float err_rtn = std::fabs(rtn_dot - exact_dot);
    std::cout << "  Exact: " << exact_dot << ", QuaRot err: " << err_quarot << ", RTN err: " << err_rtn << "\n";
    assert(err_quarot < err_rtn);

    std::cout << "[PASS] QuaRot (arXiv:2404.00456, id 47) passed!\n";
    return 0;
}
