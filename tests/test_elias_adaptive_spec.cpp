// ELIAS Adaptive Speculation (arXiv:2612.13901, manifest id 76, Bucket 3):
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
    std::cout << "[Test] ELIAS Adaptive Speculation (arXiv:2612.13901, id 76)..." << std::endl;

    EliasConfig off;
    assert(elias_adapt_length(0.9f, off) == off.default_len);
    EliasConfig cfg; cfg.enabled = true; cfg.min_len = 1; cfg.max_len = 8;
    assert(elias_adapt_length(0.0f, cfg) == 1);
    assert(elias_adapt_length(0.5f, cfg) == 4);
    assert(elias_adapt_length(1.0f, cfg) == 8);
    assert(elias_adapt_length(0.25f, cfg) <= elias_adapt_length(0.75f, cfg));

    std::cout << "[PASS] ELIAS Adaptive Speculation (arXiv:2612.13901, id 76) passed!" << std::endl;
    return 0;
}
