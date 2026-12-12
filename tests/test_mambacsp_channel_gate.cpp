// MambaCSP Hybrid Channel Gate (arXiv:2604.21957, manifest id 145, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] MambaCSP Hybrid Channel Gate (arXiv:2604.21957, id 145)..." << std::endl;

    MambaCspConfig cfg; cfg.enabled = true; cfg.gate_threshold = 0.5f;
    auto g = hybrid_channel_gate({0.9f, 0.1f, 0.5f}, cfg);
    assert(g.size() == 3 && g[0] && !g[1] && g[2]);
    MambaCspConfig off;
    auto go = hybrid_channel_gate({0.9f}, off);
    assert(go.size() == 1 && !go[0]);

    std::cout << "[PASS] MambaCSP Hybrid Channel Gate (arXiv:2604.21957, id 145) passed!" << std::endl;
    return 0;
}
