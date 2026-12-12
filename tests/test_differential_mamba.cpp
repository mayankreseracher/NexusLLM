// Differential Mamba (arXiv:2507.06204, manifest id 150, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Differential Mamba (arXiv:2507.06204, id 150)..." << std::endl;

    DifferentialMambaConfig cfg; cfg.enabled = true; cfg.beta = 1.0f;
    auto y = differential_mamba_apply({5.f, 5.f, 5.f}, cfg);
    assert(y[0] == 0.0f && y[2] == 0.0f);
    auto z = differential_mamba_apply({0.f, 10.f}, cfg);
    assert(std::fabs(z[0] + 5.f) < 1e-6f && std::fabs(z[1] - 5.f) < 1e-6f);
    DifferentialMambaConfig off;
    assert(differential_mamba_apply({5.f}, off)[0] == 5.f);

    std::cout << "[PASS] Differential Mamba (arXiv:2507.06204, id 150) passed!" << std::endl;
    return 0;
}
