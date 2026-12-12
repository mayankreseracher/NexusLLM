// MambaMIM Token Interpolation (arXiv:2408.08070, manifest id 142, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] MambaMIM Token Interpolation (arXiv:2408.08070, id 142)..." << std::endl;

    MambaMimConfig cfg; cfg.enabled = true; cfg.alpha = 0.5f;
    auto y = mamba_mim_interpolate({0.f, 10.f}, {10.f, 20.f}, cfg);
    assert(std::fabs(y[0] - 5.f) < 1e-6f && std::fabs(y[1] - 15.f) < 1e-6f);
    MambaMimConfig off;
    assert(mamba_mim_interpolate({1.f}, {9.f}, off)[0] == 1.f);

    std::cout << "[PASS] MambaMIM Token Interpolation (arXiv:2408.08070, id 142) passed!" << std::endl;
    return 0;
}
