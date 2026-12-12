// Mamba-Sea Multi-Scale Pooling (arXiv:2504.17515, manifest id 153, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Mamba-Sea Multi-Scale Pooling (arXiv:2504.17515, id 153)..." << std::endl;

    MambaSeaConfig cfg; cfg.enabled = true; cfg.windows = {4, 2};
    auto y = mambasea_multiscale_pool({0.f, 10.f, 20.f, 30.f}, cfg);
    assert(y.size() == 3);
    assert(std::fabs(y[0] - 15.f) < 1e-6f && std::fabs(y[1] - 5.f) < 1e-6f && std::fabs(y[2] - 25.f) < 1e-6f);
    MambaSeaConfig off;
    assert(mambasea_multiscale_pool({1.f, 2.f}, off) == std::vector<float>({1.f, 2.f}));

    std::cout << "[PASS] Mamba-Sea Multi-Scale Pooling (arXiv:2504.17515, id 153) passed!" << std::endl;
    return 0;
}
