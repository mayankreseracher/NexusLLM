// Vision Mamba Scan Order (arXiv:2401.09417, manifest id 149, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Vision Mamba Scan Order (arXiv:2401.09417, id 149)..." << std::endl;

    VisionMambaConfig cfg; cfg.enabled = true;
    auto o = vision_mamba_scan_order(2, 3, cfg);
    assert(o.size() == 12);
    assert(o.front() == std::make_pair(size_t(0), size_t(0)));
    assert(o[5] == std::make_pair(size_t(1), size_t(2)));
    assert(o.back() == std::make_pair(size_t(0), size_t(0)));
    VisionMambaConfig off;
    assert(vision_mamba_scan_order(2, 3, off).empty());

    std::cout << "[PASS] Vision Mamba Scan Order (arXiv:2401.09417, id 149) passed!" << std::endl;
    return 0;
}
