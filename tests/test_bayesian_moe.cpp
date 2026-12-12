// Bayesian MoE Uncertainty (arXiv:2511.08968, manifest id 100, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Bayesian MoE Uncertainty (arXiv:2511.08968, id 100)..." << std::endl;

    BayesianMoeConfig cfg; cfg.enabled = true;
    assert(bayesian_moe_uncertainty({{1.f, 2.f}, {1.f, 2.f}}, cfg) == 0.0f);
    assert(bayesian_moe_uncertainty({{0.f, 0.f}, {2.f, 2.f}}, cfg) > 0.5f);
    BayesianMoeConfig off;
    assert(bayesian_moe_uncertainty({{0.f}, {1.f}}, off) == -1.0f);

    std::cout << "[PASS] Bayesian MoE Uncertainty (arXiv:2511.08968, id 100) passed!" << std::endl;
    return 0;
}
