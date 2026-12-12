// Megatron Column-Parallel Partition (arXiv:1909.08053, manifest id 184, Bucket 8):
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
    std::cout << "[Test] Megatron Column-Parallel Partition (arXiv:1909.08053, id 184)..." << std::endl;

    MegatronPartitionConfig cfg; cfg.enabled = true; cfg.tp_size = 3;
    auto p = megatron_column_partition(10, cfg);
    assert((p == std::vector<size_t>{4, 3, 3}));
    size_t sum = 0; for (size_t v : p) sum += v;
    assert(sum == 10);
    MegatronPartitionConfig off;
    assert((megatron_column_partition(10, off) == std::vector<size_t>{10}));

    std::cout << "[PASS] Megatron Column-Parallel Partition (arXiv:1909.08053, id 184) passed!" << std::endl;
    return 0;
}
