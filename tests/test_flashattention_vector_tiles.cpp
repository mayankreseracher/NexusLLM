// FlashAttention Vector Tiles (arXiv:2608.18656, manifest id 187, Bucket 8):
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
    std::cout << "[Test] FlashAttention Vector Tiles (arXiv:2608.18656, id 187)..." << std::endl;

    std::vector<float> q = {1.f, 0.5f};
    std::vector<float> K = {1.f, 0.f, 0.f, 1.f, 0.5f, 0.5f};
    std::vector<float> V = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    FlashVectorTileConfig off;
    assert(!off.enabled);
    assert(flashattention_vector_tile(q, K, V, 3, 2, off) == std::vector<float>({0.f, 0.f}));

    FlashVectorTileConfig cfg; cfg.enabled = true; cfg.tile_keys = 2;
    auto out = flashattention_vector_tile(q, K, V, 3, 2, cfg);
    // naive dense reference
    const float scale = 1.0f / std::sqrt(2.0f);
    double denom = 0.0; double num0 = 0.0, num1 = 0.0; float mx = -1e30f;
    float sc[3];
    for (int j = 0; j < 3; ++j) { sc[j] = (q[0] * K[j * 2] + q[1] * K[j * 2 + 1]) * scale; mx = std::max(mx, sc[j]); }
    for (int j = 0; j < 3; ++j) { double p = std::exp(sc[j] - mx); denom += p; num0 += p * V[j * 2]; num1 += p * V[j * 2 + 1]; }
    assert(std::fabs(out[0] - num0 / denom) < 1e-5f && std::fabs(out[1] - num1 / denom) < 1e-5f);

    std::cout << "[PASS] FlashAttention Vector Tiles (arXiv:2608.18656, id 187) passed!" << std::endl;
    return 0;
}
