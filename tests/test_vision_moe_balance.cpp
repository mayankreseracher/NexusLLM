// Vision MoE Routing Balance (arXiv:2601.15021, manifest id 97, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Vision MoE Routing Balance (arXiv:2601.15021, id 97)..." << std::endl;

    VisionMoeBalanceConfig cfg; cfg.enabled = true;
    assert(std::fabs(vision_moe_load_entropy({1.f, 1.f, 1.f, 1.f}, cfg) - 1.0f) < 1e-5f);
    assert(vision_moe_load_entropy({1.f, 0.f, 0.f, 0.f}, cfg) < 0.01f);
    VisionMoeBalanceConfig off;
    assert(vision_moe_load_entropy({1.f, 1.f}, off) == -1.0f);

    std::cout << "[PASS] Vision MoE Routing Balance (arXiv:2601.15021, id 97) passed!" << std::endl;
    return 0;
}
