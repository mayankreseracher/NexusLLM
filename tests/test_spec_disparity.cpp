// Speculative Decoding Disparity (arXiv:2510.02128, manifest id 89, Bucket 3):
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
    std::cout << "[Test] Speculative Decoding Disparity (arXiv:2510.02128, id 89)..." << std::endl;

    std::vector<std::pair<int, int>> groups = {{90, 100}, {50, 100}, {80, 100}};
    SpecDisparityConfig cfg; cfg.enabled = true;
    assert(std::fabs(spec_acceptance_disparity(groups, cfg) - 0.4f) < 1e-6f);
    SpecDisparityConfig off;
    assert(spec_acceptance_disparity(groups, off) == -1.0f);

    std::cout << "[PASS] Speculative Decoding Disparity (arXiv:2510.02128, id 89) passed!" << std::endl;
    return 0;
}
