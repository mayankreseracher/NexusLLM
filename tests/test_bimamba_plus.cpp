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

    BimambaPlusConfig cfg; cfg.enabled = true; cfg.alpha = 1.0f; cfg.decay = 0.5f;
    auto y = bimamba_plus_scan({1.f, 0.f, 0.f}, cfg);
    assert(std::fabs(y[0] - 1.f) < 1e-6f && std::fabs(y[1] - 0.5f) < 1e-6f && std::fabs(y[2] - 0.25f) < 1e-6f);
    BimambaPlusConfig half; half.enabled = true; half.alpha = 0.5f; half.decay = 0.5f;
    auto yh = bimamba_plus_scan({1.f, 0.f, 0.f}, half);
    assert(std::fabs(yh[0] - 0.875f) < 1e-6f);

    std::cout << "[PASS] Bi-Mamba+ Alpha Mixing (arXiv:2404.15772, id 147) passed!" << std::endl;
    return 0;
}
