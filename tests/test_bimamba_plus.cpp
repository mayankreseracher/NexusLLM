// Bi-Mamba+ Alpha Mixing (arXiv:2404.15772, manifest id 147, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Bi-Mamba+ Alpha Mixing (arXiv:2404.15772, id 147)..." << std::endl;

    BimambaPlusConfig off;
    assert(!off.enabled);
    assert(bimamba_plus_scan({1.f, 0.f, 2.f}, off) == std::vector<float>({1.f, 0.f, 2.f}));

    BimambaPlusConfig cfg; cfg.enabled = true; cfg.alpha = 1.0f; cfg.decay = 0.5f;
    auto y = bimamba_plus_scan({1.f, 0.f, 2.f}, cfg);
    assert(std::fabs(y[0] - 1.f) < 1e-6f && std::fabs(y[1] - 0.5f) < 1e-6f && std::fabs(y[2] - 2.25f) < 1e-6f);
    BimambaPlusConfig half; half.enabled = true; half.alpha = 0.5f; half.decay = 0.5f;
    auto yh = bimamba_plus_scan({1.f, 0.f, 2.f}, half);
    // fwd=[1.0, 0.5, 2.25], bwd=[1.5, 1.0, 2.0] -> avg=[1.25, 0.75, 2.125]
    assert(std::fabs(yh[0] - 1.25f) < 1e-6f && std::fabs(yh[1] - 0.75f) < 1e-6f && std::fabs(yh[2] - 2.125f) < 1e-6f);

    std::cout << "[PASS] Bi-Mamba+ Alpha Mixing (arXiv:2404.15772, id 147) passed!" << std::endl;
    return 0;
}
