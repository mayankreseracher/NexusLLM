// SmartGen (arXiv:2607.28150, manifest id 39, Bucket 1):
// Proving test for selective KV cache transfer in disaggregated inference (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] SmartGen (arXiv:2607.28150, id 39) Selective Transfer...\n";

    std::vector<float> importance = {0.1f, 0.9f, 0.2f, 0.8f};

    // 1. Default-off check
    {
        SmartGenConfig off_cfg;
        assert(smartgen_select_transfer_blocks(importance, off_cfg).empty());
    }

    // 2. Enabled: transfer_ratio=0.5 -> selects {1, 3}
    SmartGenConfig cfg;
    cfg.enabled = true;
    cfg.transfer_ratio = 0.5f;
    auto sel = smartgen_select_transfer_blocks(importance, cfg);
    assert((sel == std::vector<size_t>{1, 3}));

    std::cout << "[PASS] SmartGen (arXiv:2607.28150, id 39) passed!\n";
    return 0;
}
