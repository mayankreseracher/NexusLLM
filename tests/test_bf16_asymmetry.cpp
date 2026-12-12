// BF16 Asymmetry Rounding (arXiv:2609.34272, manifest id 197, Bucket 8):
// Proving test for the core mechanism in paged_cache.cpp.

#include "paged_cache.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] BF16 Asymmetry Rounding (arXiv:2609.34272, id 197)..." << std::endl;

    Bf16RoundConfig cfg; cfg.enabled = true;
    assert(bf16_round_nearest_even(1.0f, cfg) == 1.0f);
    // Midpoint between 1.0 and 1.0078125 ties to even (1.0)
    assert(bf16_round_nearest_even(1.00390625f, cfg) == 1.0f);
    assert(std::fabs(bf16_round_nearest_even(1.005f, cfg) - 1.0078125f) < 1e-7f);
    Bf16RoundConfig off;
    assert(bf16_round_nearest_even(1.00390625f, off) == 1.00390625f);

    std::cout << "[PASS] BF16 Asymmetry Rounding (arXiv:2609.34272, id 197) passed!" << std::endl;
    return 0;
}
