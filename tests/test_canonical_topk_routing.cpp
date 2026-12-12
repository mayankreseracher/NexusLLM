// Canonical Top-k MoE Routing (arXiv:2507.11181, manifest id 101, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Canonical Top-k MoE Routing (arXiv:2507.11181, id 101)..." << std::endl;

    std::vector<float> logits = {0.1f, 0.9f, 0.3f, 2.0f, 0.0f, 0.1f};
    CanonicalTopkConfig cfg; cfg.enabled = true; cfg.top_k = 2;
    auto r = canonical_topk_route(logits, 3, cfg);
    assert(r.size() == 2 && r[0][0] == 1 && r[0][1] == 2 && r[1][0] == 0);
    CanonicalTopkConfig off;
    assert(canonical_topk_route(logits, 3, off).empty());

    std::cout << "[PASS] Canonical Top-k MoE Routing (arXiv:2507.11181, id 101) passed!" << std::endl;
    return 0;
}
