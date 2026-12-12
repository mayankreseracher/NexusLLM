// Test: Unified AI Gateway (arXiv:2609.06940, manifest id 43, Bucket 1)
#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

int main() {
    using namespace nexus;

    UnifiedGatewayConfig off_cfg;
    assert(!off_cfg.enabled);
    assert(select_gateway_route({0.9f, 0.8f}, {0.5f, 0.2f}, {false, true}, off_cfg) == -1);

    UnifiedGatewayConfig cfg;
    cfg.enabled = true;
    cfg.cache_hit_bonus = 0.5f;
    cfg.cost_weight = 0.3f;

    // Route 0: 0.90 - 0.3*0.8 + 0.0 = 0.66
    // Route 1: 0.75 - 0.3*0.2 + 0.5 = 1.19 (wins via KV hit + lower cost)
    // Route 2: 0.85 - 0.3*0.5 + 0.0 = 0.70
    int chosen = select_gateway_route({0.90f, 0.75f, 0.85f}, {0.8f, 0.2f, 0.5f}, {false, true, false}, cfg);
    assert(chosen == 1);

    std::cout << "[PASS] Unified AI Gateway (arXiv:2609.06940, id 43) passed!\n";
    return 0;
}
