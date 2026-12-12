// Long-Vector Tile Reorientation (arXiv:2610.29489, manifest id 199, Bucket 8):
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
    std::cout << "[Test] Long-Vector Tile Reorientation (arXiv:2610.29489, id 199)..." << std::endl;

    ReorientConfig cfg; cfg.enabled = true;
    auto t = reorient_tile({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, 2, 3, cfg);
    assert((t == std::vector<float>{1.f, 4.f, 2.f, 5.f, 3.f, 6.f}));
    ReorientConfig off;
    assert(reorient_tile({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, 2, 3, off)[1] == 2.f);

    std::cout << "[PASS] Long-Vector Tile Reorientation (arXiv:2610.29489, id 199) passed!" << std::endl;
    return 0;
}
