// GEM Graph-Enhanced MoE (arXiv:2605.04449, manifest id 98, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] GEM Graph-Enhanced MoE (arXiv:2605.04449, id 98)..." << std::endl;

    std::vector<float> w = {1.0f, 0.0f, 0.0f};
    std::vector<std::vector<size_t>> nb = {{1}, {0, 2}, {1}};
    GemConfig cfg; cfg.enabled = true; cfg.alpha = 0.5f;
    auto s = gem_graph_smooth(w, nb, cfg);
    assert(std::fabs(s[0] - 0.5f) < 1e-6f && std::fabs(s[1] - 0.25f) < 1e-6f && std::fabs(s[2] - 0.0f) < 1e-6f);
    GemConfig off;
    assert(gem_graph_smooth(w, nb, off) == w);

    std::cout << "[PASS] GEM Graph-Enhanced MoE (arXiv:2605.04449, id 98) passed!" << std::endl;
    return 0;
}
