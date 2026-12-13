// Mamba-in-Mamba Nested Scan (arXiv:2403.02148, manifest id 148, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Mamba-in-Mamba Nested Scan (arXiv:2403.02148, id 148)..." << std::endl;

    MimIstdConfig off;
    assert(!off.enabled);
    assert(mamba_in_mamba_context({0.f, 10.f, 20.f, 30.f}, off) == std::vector<float>({0.f, 10.f, 20.f, 30.f}));

    MimIstdConfig cfg; cfg.enabled = true; cfg.block = 2; cfg.residual_scale = 0.5f;
    auto y = mamba_in_mamba_context({0.f, 10.f, 20.f, 30.f}, cfg);
    assert(std::fabs(y[0] - 2.5f) < 1e-6f && std::fabs(y[3] - 42.5f) < 1e-6f);
    auto c = mamba_in_mamba_context({4.f, 4.f, 4.f, 4.f}, cfg);
    assert(std::fabs(c[1] - 6.f) < 1e-6f);

    std::cout << "[PASS] Mamba-in-Mamba Nested Scan (arXiv:2403.02148, id 148) passed!" << std::endl;
    return 0;
}
