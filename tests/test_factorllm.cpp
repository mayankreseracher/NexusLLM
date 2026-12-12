// FactorLLM Knowledge Factorization (arXiv:2408.11855, manifest id 107, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] FactorLLM Knowledge Factorization (arXiv:2408.11855, id 107)..." << std::endl;

    FactorLlmConfig cfg; cfg.enabled = true;
    auto out = factorllm_combine({0.5f, 0.5f}, {1.f, 2.f, 3.f, 4.f}, 2, cfg);
    assert(out.size() == 2 && std::fabs(out[0] - 2.0f) < 1e-6f && std::fabs(out[1] - 3.0f) < 1e-6f);
    FactorLlmConfig off;
    auto zo = factorllm_combine({1.f}, {5.f, 6.f}, 2, off);
    assert(zo.size() == 2 && zo[0] == 0.0f && zo[1] == 0.0f);

    std::cout << "[PASS] FactorLLM Knowledge Factorization (arXiv:2408.11855, id 107) passed!" << std::endl;
    return 0;
}
