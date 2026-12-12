// WDMoE Expert Placement (arXiv:2405.03131, manifest id 105, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] WDMoE Expert Placement (arXiv:2405.03131, id 105)..." << std::endl;

    std::vector<float> lat = {5.f, 1.f, 3.f, 1.f, 9.f, 2.f};
    WdmoePlaceConfig cfg; cfg.enabled = true;
    auto p = wdmoe_place_experts(lat, 3, cfg);
    assert(p.size() == 2 && p[0] == 1 && p[1] == 0);
    WdmoePlaceConfig off;
    assert(wdmoe_place_experts(lat, 3, off).empty());

    std::cout << "[PASS] WDMoE Expert Placement (arXiv:2405.03131, id 105) passed!" << std::endl;
    return 0;
}
