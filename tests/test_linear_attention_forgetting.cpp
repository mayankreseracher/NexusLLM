// Linear-Attention Forgetting Bound (arXiv:2602.23197, manifest id 143, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Linear-Attention Forgetting Bound (arXiv:2602.23197, id 143)..." << std::endl;

    ForgettingBoundConfig cfg; cfg.enabled = true;
    assert(linear_attention_retention(0, 0.1f, 1.0f, cfg) == 1.0f);
    float r1 = linear_attention_retention(10, 0.1f, 1.0f, cfg);
    float r2 = linear_attention_retention(100, 0.1f, 1.0f, cfg);
    assert(r1 > r2 && r2 > 0.0f && std::fabs(r1 - 0.5f) < 1e-6f);
    ForgettingBoundConfig off;
    assert(linear_attention_retention(100, 0.1f, 1.0f, off) == 1.0f);

    std::cout << "[PASS] Linear-Attention Forgetting Bound (arXiv:2602.23197, id 143) passed!" << std::endl;
    return 0;
}
