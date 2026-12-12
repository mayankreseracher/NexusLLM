// EvoMoE Expert Evolution (arXiv:2505.23830, manifest id 103, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] EvoMoE Expert Evolution (arXiv:2505.23830, id 103)..." << std::endl;

    EvomoeConfig cfg; cfg.enabled = true; cfg.retire_threshold = 0.05f;
    auto m = evomoe_active_mask({100.f, 1.f, 50.f, 0.f}, cfg);
    assert(m.size() == 4 && m[0] && !m[1] && m[2] && !m[3]);
    EvomoeConfig off;
    auto mo = evomoe_active_mask({0.f, 0.f}, off);
    assert(mo[0] && mo[1]);

    std::cout << "[PASS] EvoMoE Expert Evolution (arXiv:2505.23830, id 103) passed!" << std::endl;
    return 0;
}
