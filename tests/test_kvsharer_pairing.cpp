// KVSharer (arXiv:2410.18517, manifest id 45, Bucket 1):
// Proving test for layer-wise dissimilar KV cache sharing (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] KVSharer (arXiv:2410.18517, id 45) Dissimilar Pairing...\n";

    // Layers 0 and 1 are identical; layers 2 and 3 are opposite (-1, +1) -> lowest cosine sim (-1.0)
    std::vector<std::vector<float>> layer_kvs = {
        {1.0f, 0.0f},
        {1.0f, 0.0f},
        {0.0f, 1.0f},
        {0.0f, -1.0f}
    };

    // 1. Default-off check
    {
        KVSharerConfig off_cfg;
        assert(kvsharer_select_dissimilar_pairs(layer_kvs, off_cfg).empty());
    }

    // 2. Enabled: must pair (2, 3) first because cosine_sim(2, 3) = -1.0
    KVSharerConfig cfg;
    cfg.enabled = true;
    cfg.max_pairs = 1;
    auto pairs = kvsharer_select_dissimilar_pairs(layer_kvs, cfg);
    assert(pairs.size() == 1);
    assert(pairs[0].first == 2 && pairs[0].second == 3);

    std::cout << "[PASS] KVSharer (arXiv:2410.18517, id 45) passed!\n";
    return 0;
}
