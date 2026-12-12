// FlashAttention IO Cost Model (arXiv:2412.03317, manifest id 196, Bucket 8):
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
    std::cout << "[Test] FlashAttention IO Cost Model (arXiv:2412.03317, id 196)..." << std::endl;

    FlashIoConfig cfg; cfg.enabled = true; cfg.tile_cols = 64;
    const size_t fa = flashattention_io_bytes(1024, 64, cfg);
    const size_t naive = naive_attention_io_bytes(1024, 64, cfg);
    assert(fa > 0 && naive > fa);
    FlashIoConfig off;
    assert(flashattention_io_bytes(1024, 64, off) == 0);

    std::cout << "[PASS] FlashAttention IO Cost Model (arXiv:2412.03317, id 196) passed!" << std::endl;
    return 0;
}
