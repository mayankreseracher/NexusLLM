// SF-Mamba Direction Selection (arXiv:2603.16423, manifest id 151, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] SF-Mamba Direction Selection (arXiv:2603.16423, id 151)..." << std::endl;

    SfMambaConfig cfg; cfg.enabled = true; cfg.margin = 0.1f;
    assert(sf_mamba_select_direction({10.f, 1.f, 1.f}, cfg) == "FORWARD");
    assert(sf_mamba_select_direction({1.f, 1.f, 10.f}, cfg) == "REVERSE");
    SfMambaConfig off;
    assert(sf_mamba_select_direction({1.f, 1.f, 10.f}, off) == "FORWARD");

    std::cout << "[PASS] SF-Mamba Direction Selection (arXiv:2603.16423, id 151) passed!" << std::endl;
    return 0;
}
