// Secure Speculative Decoding (arXiv:2610.08678, manifest id 85, Bucket 3):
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
    std::cout << "[Test] Secure Speculative Decoding (arXiv:2610.08678, id 85)..." << std::endl;

    std::vector<float> q = {0.5f, 0.3f, 0.1f, 0.02f};
    SecureSpecConfig cfg; cfg.enabled = true; cfg.trust_topk = 2; cfg.min_target_prob = 0.05f;
    assert(secure_spec_accept(0, q, cfg) == true);
    assert(secure_spec_accept(1, q, cfg) == true);
    assert(secure_spec_accept(2, q, cfg) == false);   // rank 2 outside trust top-2
    assert(secure_spec_accept(3, q, cfg) == false);   // below prob floor
    SecureSpecConfig off;
    assert(secure_spec_accept(0, q, off) == false);

    std::cout << "[PASS] Secure Speculative Decoding (arXiv:2610.08678, id 85) passed!" << std::endl;
    return 0;
}
