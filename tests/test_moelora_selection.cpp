// MoELoRA Contrastive Selection (arXiv:2402.12851, manifest id 109, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] MoELoRA Contrastive Selection (arXiv:2402.12851, id 109)..." << std::endl;

    MoeloraConfig cfg; cfg.enabled = true;
    assert(moelora_select_expert({0.2f, 0.9f, 0.3f}, cfg) == 1);
    MoeloraConfig off;
    assert(moelora_select_expert({0.2f, 0.9f}, off) == -1);

    std::cout << "[PASS] MoELoRA Contrastive Selection (arXiv:2402.12851, id 109) passed!" << std::endl;
    return 0;
}
