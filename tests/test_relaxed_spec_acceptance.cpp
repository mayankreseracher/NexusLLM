// Relaxed Speculative Acceptance (arXiv:2607.08690, manifest id 88, Bucket 3):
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
    std::cout << "[Test] Relaxed Speculative Acceptance (arXiv:2607.08690, id 88)..." << std::endl;

    std::vector<float> q = {0.5f, 0.3f, 0.1f, 0.1f};
    RelaxedSpecConfig relaxed; relaxed.enabled = true; relaxed.beta = 0.5f;
    assert(relaxed_spec_accept(q, 1, relaxed) == true);    // 0.3 >= 0.25
    assert(relaxed_spec_accept(q, 2, relaxed) == false);   // 0.1 < 0.25
    RelaxedSpecConfig strict;                              // disabled -> beta=1
    assert(relaxed_spec_accept(q, 1, strict) == false);
    assert(relaxed_spec_accept(q, 0, strict) == true);

    std::cout << "[PASS] Relaxed Speculative Acceptance (arXiv:2607.08690, id 88) passed!" << std::endl;
    return 0;
}
