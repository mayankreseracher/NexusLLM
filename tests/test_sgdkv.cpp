// SGD-KV (arXiv:2609.03235, manifest id 25, Bucket 1):
// Proving test for summarization-guided KV cache compression (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] SGD-KV (arXiv:2609.03235, id 25) Summarization Compression...\n";

    // 4 tokens x 2 dims: old={1,3}, {3,1} -> summary={2,2}; recent={5,5}, {7,7}
    std::vector<float> kv_seq = {1.0f, 3.0f, 3.0f, 1.0f, 5.0f, 5.0f, 7.0f, 7.0f};

    // 1. Default-off check
    {
        SGDKVConfig off_cfg;
        assert(sgdkv_compress_segment(kv_seq, 2, off_cfg).empty());
    }

    // 2. Enabled: recent_window=2 -> 3 tokens x 2 dims = 6 floats
    SGDKVConfig cfg;
    cfg.enabled = true;
    cfg.recent_window = 2;
    auto comp = sgdkv_compress_segment(kv_seq, 2, cfg);
    assert(comp.size() == 6);
    assert(std::fabs(comp[0] - 2.0f) < 1e-5f && std::fabs(comp[1] - 2.0f) < 1e-5f);
    assert(comp[2] == 5.0f && comp[4] == 7.0f);

    std::cout << "[PASS] SGD-KV (arXiv:2609.03235, id 25) passed!\n";
    return 0;
}
