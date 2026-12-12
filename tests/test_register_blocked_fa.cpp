// Register-Blocked FA Tile Sizing (arXiv:2602.11016, manifest id 200, Bucket 8):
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
    std::cout << "[Test] Register-Blocked FA Tile Sizing (arXiv:2602.11016, id 200)..." << std::endl;

    RegisterBlockConfig cfg; cfg.enabled = true; cfg.register_budget_floats = 256;
    assert(register_block_rows(64, cfg) == 2);
    assert(register_block_rows(128, cfg) == 1);
    assert(register_block_rows(32, cfg) == 4);
    RegisterBlockConfig off;
    assert(register_block_rows(64, off) == 1);

    std::cout << "[PASS] Register-Blocked FA Tile Sizing (arXiv:2602.11016, id 200) passed!" << std::endl;
    return 0;
}
