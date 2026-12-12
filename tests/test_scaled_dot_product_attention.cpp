// Scaled Dot-Product Attention (arXiv:1706.03762, manifest id 185, Bucket 8):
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
    std::cout << "[Test] Scaled Dot-Product Attention (arXiv:1706.03762, id 185)..." << std::endl;

    ScaledDotProductConfig cfg; cfg.enabled = true;
    std::vector<float> Z = {0.f, 0.f, 0.f, 0.f};           // zero Q -> uniform attention
    std::vector<float> V = {1.f, 2.f, 3.f, 4.f};
    auto out = scaled_dot_product_attention(Z, Z, V, 2, 2, cfg);
    assert(std::fabs(out[0] - 2.f) < 1e-6f && std::fabs(out[1] - 3.f) < 1e-6f);
    assert(std::fabs(out[2] - 2.f) < 1e-6f && std::fabs(out[3] - 3.f) < 1e-6f);
    ScaledDotProductConfig off;
    auto zo = scaled_dot_product_attention(Z, Z, V, 2, 2, off);
    assert(zo[0] == 0.0f);

    std::cout << "[PASS] Scaled Dot-Product Attention (arXiv:1706.03762, id 185) passed!" << std::endl;
    return 0;
}
