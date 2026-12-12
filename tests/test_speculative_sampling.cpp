// Speculative Sampling Acceptance (arXiv:2203.16487, manifest id 78, Bucket 3):
// Proving test for the core mechanism in spec_attn.cpp.

#include "spec_attn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Speculative Sampling Acceptance (arXiv:2203.16487, id 78)..." << std::endl;

    SpecSamplingConfig cfg; cfg.enabled = true;
    std::vector<float> p = {0.5f, 0.3f, 0.2f}, q = {0.4f, 0.4f, 0.2f};
    // draft=1: accept prob min(1, 0.4/0.3)=1 -> always accepted
    assert(speculative_accept_token(1, p, q, 0.99f, cfg) == 1);
    // draft=0: accept prob 0.8; u=0.9 rejects -> residual argmax is token 1 (0.4-0.3)
    assert(speculative_accept_token(0, p, q, 0.9f, cfg) == 1);
    assert(speculative_accept_token(0, p, q, 0.1f, cfg) == 0);
    SpecSamplingConfig off;
    assert(speculative_accept_token(0, p, q, 0.1f, off) == -1);

    std::cout << "[PASS] Speculative Sampling Acceptance (arXiv:2203.16487, id 78) passed!" << std::endl;
    return 0;
}
