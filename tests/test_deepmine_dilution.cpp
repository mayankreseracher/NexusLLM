// DeepMine-Mamba Dilution Rescaling (arXiv:2606.08781, manifest id 155, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] DeepMine-Mamba Dilution Rescaling (arXiv:2606.08781, id 155)..." << std::endl;

    DeepMineConfig cfg; cfg.enabled = true;
    auto y = dilution_rescaled_state({8.f, -8.f}, 4, cfg);
    assert(std::fabs(y[0] - 4.f) < 1e-6f && std::fabs(y[1] + 4.f) < 1e-6f);
    auto y1 = dilution_rescaled_state({8.f}, 1, cfg);
    assert(y1[0] == 8.f);
    DeepMineConfig off;
    assert(dilution_rescaled_state({8.f}, 16, off)[0] == 8.f);

    std::cout << "[PASS] DeepMine-Mamba Dilution Rescaling (arXiv:2606.08781, id 155) passed!" << std::endl;
    return 0;
}
