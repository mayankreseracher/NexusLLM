// FLASH-D Hidden Division (arXiv:2505.14201, manifest id 188, Bucket 8):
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
    std::cout << "[Test] FLASH-D Hidden Division (arXiv:2505.14201, id 188)..." << std::endl;

    FlashDConfig off;
    assert(!off.enabled);
    assert(flashd_hidden_normalize({14.f, 21.f}, 7.0f, off) == std::vector<float>({14.f, 21.f}));

    FlashDConfig cfg; cfg.enabled = true; cfg.newton_iters = 3;
    float r = flashd_reciprocal_approx(7.0f, cfg);
    assert(std::fabs(r * 7.0f - 1.0f) < 1e-4f);
    auto y = flashd_hidden_normalize({14.f, 21.f}, 7.0f, cfg);
    assert(std::fabs(y[0] - 2.f) < 1e-3f && std::fabs(y[1] - 3.f) < 1e-3f);

    std::cout << "[PASS] FLASH-D Hidden Division (arXiv:2505.14201, id 188) passed!" << std::endl;
    return 0;
}
