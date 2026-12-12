// WDMoE Latency-Aware Routing (arXiv:2411.06681, manifest id 106, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] WDMoE Latency-Aware Routing (arXiv:2411.06681, id 106)..." << std::endl;

    WdmoeRouteConfig cfg; cfg.enabled = true; cfg.latency_weight = 1.0f;
    // expert0: 0.9-1.0=-0.1 ; expert1: 0.8-0.1=0.7 -> picks 1
    assert(wdmoe_select_expert({0.9f, 0.8f}, {10.f, 1.f}, cfg) == 1);
    WdmoeRouteConfig off;
    assert(wdmoe_select_expert({0.9f, 0.8f}, {10.f, 1.f}, off) == -1);

    std::cout << "[PASS] WDMoE Latency-Aware Routing (arXiv:2411.06681, id 106) passed!" << std::endl;
    return 0;
}
