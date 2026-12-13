// Fused Exp2-Multiply (arXiv:2505.14314, manifest id 191, Bucket 8):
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
    std::cout << "[Test] Fused Exp2-Multiply (arXiv:2505.14314, id 191)..." << std::endl;

    FusedExp2Config off;
    assert(!off.enabled);
    assert(std::fabs(fused_exp2_approx(1.25f, off) - std::exp2(1.25f)) < 1e-6f);

    FusedExp2Config cfg; cfg.enabled = true;
    for (float x : {-2.5f, -0.3f, 0.0f, 0.7f, 3.25f}) {
        const float approx = fused_exp2_approx(x, cfg);
        const float exact = std::exp2(x);
        assert(std::fabs(approx - exact) / exact < 0.01f);
    }
    assert(std::fabs(fused_exp2_approx(0.0f, cfg) - 1.0f) < 1e-6f);

    std::cout << "[PASS] Fused Exp2-Multiply (arXiv:2505.14314, id 191) passed!" << std::endl;
    return 0;
}
