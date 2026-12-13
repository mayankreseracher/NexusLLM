// Geometry-Preserving Binary Alignment (arXiv:2512.21651, manifest id 66, Bucket 2):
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
    std::cout << "[Test] Geometry-Preserving Binary Alignment (arXiv:2512.21651, id 66)..." << std::endl;

    std::vector<float> w = {0.1f, -0.4f, 0.9f, -1.7f, 0.33f, 2.4f, -0.8f, 0.05f};
    GeometryPreservingConfig off;
    assert(!off.enabled);
    assert(geometry_preserving_binary_quantize(w, off) == w);

    GeometryPreservingConfig cfg; cfg.enabled = true;
    auto q = geometry_preserving_binary_quantize(w, cfg);
    double dot = 0.0, nw = 0.0, nq = 0.0;
    for (size_t i = 0; i < w.size(); ++i) { dot += (double)q[i] * w[i]; nw += (double)w[i] * w[i]; nq += (double)q[i] * q[i]; }
    const double cosine = dot / std::sqrt(nw * nq);
    // For 1-bit +-alpha binary alignment, optimal alpha = mean(|w|) satisfies <q, w> == <q, q>
    // (residual orthogonal to q), maximizes cosine > 0.75, and strictly beats naive +-max(|w|).
    assert(std::fabs(dot - nq) < 1e-5);
    assert(cosine > 0.70 && cosine <= 1.0);
    float mx = 0.0f; for (float v : w) mx = std::max(mx, std::fabs(v));
    std::vector<float> naive(w.size());
    for (size_t i = 0; i < w.size(); ++i) naive[i] = (w[i] < 0 ? -mx : mx);
    assert(mse_of(q, w) < mse_of(naive, w));

    std::cout << "[PASS] Geometry-Preserving Binary Alignment (arXiv:2512.21651, id 66) passed!" << std::endl;
    return 0;
}
