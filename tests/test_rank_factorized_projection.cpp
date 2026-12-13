// Rank-Factorized Implicit Bias Projection (arXiv:2603.06738, manifest id 193, Bucket 8):
// Proving test for the core mechanism in paged_cache.cpp.

#include "paged_cache.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Rank-Factorized Implicit Bias Projection (arXiv:2603.06738, id 193)..." << std::endl;

    RankFactorizedConfig off;
    assert(!off.enabled);
    assert(rank_factorized_project({1.f, 2.f}, {1.f, 0.f, 0.f, 1.f}, {1.f, 0.f, 0.f, 2.f}, 1, 2, 2, 2, off) == std::vector<float>({0.f, 0.f}));

    RankFactorizedConfig cfg; cfg.enabled = true;
    // x=[1,2], A=I(2), B=[[1,0],[0,2]] -> y=[1,4]
    auto y = rank_factorized_project({1.f, 2.f}, {1.f, 0.f, 0.f, 1.f}, {1.f, 0.f, 0.f, 2.f}, 1, 2, 2, 2, cfg);
    assert(std::fabs(y[0] - 1.f) < 1e-6f && std::fabs(y[1] - 4.f) < 1e-6f);

    std::cout << "[PASS] Rank-Factorized Implicit Bias Projection (arXiv:2603.06738, id 193) passed!" << std::endl;
    return 0;
}
