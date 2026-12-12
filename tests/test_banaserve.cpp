// BanaServe (arXiv:2510.13223, manifest id 4, Bucket 1):
// Proving test for unified KV cache load balancing via dynamic migration (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] BanaServe (arXiv:2510.13223, id 4) KV Migration...\n";

    // 1. Default-off check
    {
        BanaServeConfig off_cfg;
        assert(banaserve_compute_migration({90, 10}, 100, off_cfg) == 0);
    }

    // 2. Enabled: balanced {50, 45} -> 0; imbalanced {90, 10} -> migrate 40 blocks
    BanaServeConfig cfg;
    cfg.enabled = true;
    cfg.imbalance_threshold = 0.25f;
    assert(banaserve_compute_migration({50, 45}, 100, cfg) == 0);
    assert(banaserve_compute_migration({90, 10}, 100, cfg) == 40);

    std::cout << "[PASS] BanaServe (arXiv:2510.13223, id 4) passed!\n";
    return 0;
}
