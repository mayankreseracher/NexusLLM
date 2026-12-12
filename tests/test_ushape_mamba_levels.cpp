// U-Shape Mamba Levels (arXiv:2504.13499, manifest id 154, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] U-Shape Mamba Levels (arXiv:2504.13499, id 154)..." << std::endl;

    UshapeMambaConfig cfg; cfg.enabled = true;
    auto lv = ushape_mamba_levels(8, cfg);
    assert((lv == std::vector<size_t>{8, 4, 2, 1, 2, 4, 8}));
    UshapeMambaConfig off;
    assert((ushape_mamba_levels(8, off) == std::vector<size_t>{8}));

    std::cout << "[PASS] U-Shape Mamba Levels (arXiv:2504.13499, id 154) passed!" << std::endl;
    return 0;
}
