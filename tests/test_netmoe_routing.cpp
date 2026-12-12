// Network MoE Congestion-Aware Routing (arXiv:2402.09756, manifest id 110, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Network MoE Congestion-Aware Routing (arXiv:2402.09756, id 110)..." << std::endl;

    NetmoeConfig cfg; cfg.enabled = true;
    // e0: 0.9/10=0.09 ; e1: 0.8/1=0.8 -> picks 1 despite lower raw score
    assert(netmoe_select_expert({0.9f, 0.8f}, {9.f, 0.f}, cfg) == 1);
    NetmoeConfig off;
    assert(netmoe_select_expert({0.9f, 0.8f}, {9.f, 0.f}, off) == -1);

    std::cout << "[PASS] Network MoE Congestion-Aware Routing (arXiv:2402.09756, id 110) passed!" << std::endl;
    return 0;
}
