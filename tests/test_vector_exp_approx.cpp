// Vectorized Schraudolph Exp (arXiv:2510.06834, manifest id 192, Bucket 8):
// Proving test for the core mechanism in paged_cache.cpp.

#include "paged_cache.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Vectorized Schraudolph Exp (arXiv:2510.06834, id 192)..." << std::endl;

    VectorExpConfig off;
    assert(!off.enabled);
    assert(std::fabs(vector_exp_approx({0.5f}, off)[0] - std::exp(0.5f)) < 1e-6f);

    VectorExpConfig cfg; cfg.enabled = true;
    std::vector<float> xs = {-1.f, 0.f, 0.5f, 1.f};
    auto ys = vector_exp_approx(xs, cfg);
    for (size_t i = 0; i < xs.size(); ++i) {
        assert(std::isfinite(ys[i]) && ys[i] > 0.0f);
        const float exact = std::exp(xs[i]);
        assert(std::fabs(ys[i] - exact) / exact < 0.15f);
    }
    assert(ys[0] < ys[1] && ys[1] < ys[2] && ys[2] < ys[3]);

    std::cout << "[PASS] Vectorized Schraudolph Exp (arXiv:2510.06834, id 192) passed!" << std::endl;
    return 0;
}
