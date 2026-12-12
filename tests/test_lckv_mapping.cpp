// Layer-Condensed KV Cache (arXiv:2405.10637, manifest id 24, Bucket 1):
// Proving test for layer-condensed KV anchor mapping (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <set>

using namespace nexus;

int main() {
    std::cout << "[Test] Layer-Condensed KV Cache (arXiv:2405.10637, id 24)...\n";

    // 1. Default-off check: identity mapping
    {
        LayerCondensedKVConfig off_cfg;
        assert(map_lckv_layer(15, off_cfg) == 15);
    }

    // 2. Enabled: 32 layers condensed to 4 anchor layers (8x KV memory reduction)
    LayerCondensedKVConfig cfg;
    cfg.enabled = true;
    cfg.num_layers = 32;
    cfg.num_condensed_layers = 4;

    std::set<size_t> unique_anchors;
    for (size_t l = 0; l < 32; ++l) {
        unique_anchors.insert(map_lckv_layer(l, cfg));
    }
    assert(unique_anchors.size() == 4);

    std::cout << "[PASS] Layer-Condensed KV Cache (arXiv:2405.10637, id 24) passed!\n";
    return 0;
}
