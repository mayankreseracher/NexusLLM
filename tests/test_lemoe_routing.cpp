// LEMoE Edit-Locality Routing (arXiv:2406.20030, manifest id 102, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] LEMoE Edit-Locality Routing (arXiv:2406.20030, id 102)..." << std::endl;

    LemoeConfig cfg; cfg.enabled = true; cfg.edit_threshold = 0.7f;
    auto m = lemoe_edit_mask({0.9f, 0.2f, 0.7f}, cfg);
    assert(m.size() == 3 && m[0] && !m[1] && m[2]);
    LemoeConfig off;
    auto mo = lemoe_edit_mask({0.9f}, off);
    assert(mo.size() == 1 && !mo[0]);

    std::cout << "[PASS] LEMoE Edit-Locality Routing (arXiv:2406.20030, id 102) passed!" << std::endl;
    return 0;
}
