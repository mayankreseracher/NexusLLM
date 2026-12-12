// Representation Shift for FlashAttention (arXiv:2508.00367, manifest id 190, Bucket 8):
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
    std::cout << "[Test] Representation Shift for FlashAttention (arXiv:2508.00367, id 190)..." << std::endl;

    RepresentationShiftConfig cfg; cfg.enabled = true;
    auto y = representation_shift({1.f, 5.f, 3.f}, cfg);
    assert(y[0] == -4.f && y[1] == 0.f && y[2] == -2.f);
    for (float v : y) assert(v <= 0.0f);
    RepresentationShiftConfig off;
    assert(representation_shift({1.f, 5.f}, off)[1] == 5.f);

    std::cout << "[PASS] Representation Shift for FlashAttention (arXiv:2508.00367, id 190) passed!" << std::endl;
    return 0;
}
