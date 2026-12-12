// Cachemir Homomorphic Packed Ops (arXiv:2602.11470, manifest id 8, Bucket 1):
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
    std::cout << "[Test] Cachemir Homomorphic Packed Ops (arXiv:2602.11470, id 8)..." << std::endl;

    CachemirConfig cfg; cfg.enabled = true; cfg.modulus = 100;
    auto s = cachemir_homomorphic_add({90, 5}, {20, 7}, cfg);
    assert(s.size() == 2 && s[0] == 10 && s[1] == 12);
    CachemirConfig off;
    assert((cachemir_homomorphic_add({90}, {20}, off) == std::vector<int64_t>{90}));

    std::cout << "[PASS] Cachemir Homomorphic Packed Ops (arXiv:2602.11470, id 8) passed!" << std::endl;
    return 0;
}
