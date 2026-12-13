// Hybrid Float-Log Exp (arXiv:2511.00295, manifest id 195, Bucket 8):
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
    std::cout << "[Test] Hybrid Float-Log Exp (arXiv:2511.00295, id 195)..." << std::endl;

    HybridExpConfig off;
    assert(!off.enabled);
    assert(std::fabs(hybrid_exp(-20.0f, off) - std::exp(-20.0f)) < 1e-12f);

    HybridExpConfig cfg; cfg.enabled = true;
    assert(std::fabs(hybrid_exp(0.0f, cfg) - 1.0f) < 1e-6f);
    assert(std::fabs(hybrid_exp(1.0f, cfg) - std::exp(1.0f)) < 1e-6f);
    assert(hybrid_exp(-20.0f, cfg) < 1e-8f && hybrid_exp(-20.0f, cfg) > 0.0f);
    assert(hybrid_exp(-20.0f, cfg) < hybrid_exp(-11.0f, cfg));

    std::cout << "[PASS] Hybrid Float-Log Exp (arXiv:2511.00295, id 195) passed!" << std::endl;
    return 0;
}
