// SciDFM Domain-Conditioned Routing (arXiv:2409.18412, manifest id 108, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] SciDFM Domain-Conditioned Routing (arXiv:2409.18412, id 108)..." << std::endl;

    SciDfmConfig cfg; cfg.enabled = true;
    auto m = scidfm_domain_mask(3, 16, cfg);
    assert(m.size() == 16);
    bool any = false; for (bool v : m) any = any || v;
    assert(any);
    SciDfmConfig off;
    auto mo = scidfm_domain_mask(3, 4, off);
    assert(mo.size() == 4 && mo[0] && mo[3]);  // disabled: unrestricted

    std::cout << "[PASS] SciDFM Domain-Conditioned Routing (arXiv:2409.18412, id 108) passed!" << std::endl;
    return 0;
}
