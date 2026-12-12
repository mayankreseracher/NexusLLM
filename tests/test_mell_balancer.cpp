// Mell (arXiv:2501.06709, manifest id 12, Bucket 1):
// Proving test for multi-GPU KV cache load balancing and migration (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>

using namespace nexus;

int main() {
    std::cout << "[Test] Mell (arXiv:2501.06709, id 12) Multi-GPU KV Balancer...\n";

    // 1. Default-off check
    {
        MellKVBalancer off_bal;
        assert(off_bal.allocate_on_least_loaded(4) == -1);
    }

    // 2. Enabled: 2 GPUs, 16 blocks each -> balanced allocation + migration
    MellConfig cfg;
    cfg.enabled = true;
    cfg.num_gpus = 2;
    cfg.blocks_per_gpu = 16;
    MellKVBalancer bal(cfg);

    assert(bal.allocate_on_least_loaded(10) == 0);
    assert(bal.allocate_on_least_loaded(4) == 1);
    assert(bal.used_blocks(0) == 10 && bal.used_blocks(1) == 4);

    assert(bal.migrate_blocks(0, 1, 3));
    assert(bal.used_blocks(0) == 7 && bal.used_blocks(1) == 7);

    std::cout << "[PASS] Mell (arXiv:2501.06709, id 12) passed!\n";
    return 0;
}
