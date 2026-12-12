// Task-Conditioned Routing Signatures (arXiv:2603.11114, manifest id 99, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Task-Conditioned Routing Signatures (arXiv:2603.11114, id 99)..." << std::endl;

    std::vector<float> sig = {1.0f, 0.0f};
    std::vector<float> cents = {1.f, 0.f, 0.f, 1.f, -1.f, 0.f};
    TaskSignatureConfig cfg; cfg.enabled = true; cfg.top_k = 2;
    auto top = task_signature_topk(sig, cents, 2, cfg);
    assert(top.size() == 2 && top[0] == 0 && top[1] == 1);
    TaskSignatureConfig off;
    assert(task_signature_topk(sig, cents, 2, off).empty());

    std::cout << "[PASS] Task-Conditioned Routing Signatures (arXiv:2603.11114, id 99) passed!" << std::endl;
    return 0;
}
