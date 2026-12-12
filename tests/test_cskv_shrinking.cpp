// CSKV (arXiv:2409.10593, manifest id 33, Bucket 1):
// Proving test for channel-wise KV cache shrinking (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] CSKV (arXiv:2409.10593, id 33) Channel Shrinking...\n";

    // 2 tokens x 4 dims; channels 1 and 3 carry all energy
    std::vector<float> kv_seq = {
        0.0f, 3.0f, 0.0f, -2.0f,
        0.0f, 4.0f, 0.0f, -1.0f
    };

    // 1. Default-off check
    {
        CSKVConfig off_cfg;
        assert(cskv_shrink_channels(kv_seq, 4, off_cfg).empty());
    }

    // 2. Enabled: keep_channels=2 -> selects channels {1, 3}
    CSKVConfig cfg;
    cfg.enabled = true;
    cfg.keep_channels = 2;
    auto shrunk = cskv_shrink_channels(kv_seq, 4, cfg);
    assert((shrunk == std::vector<float>{3.0f, -2.0f, 4.0f, -1.0f}));

    std::cout << "[PASS] CSKV (arXiv:2409.10593, id 33) passed!\n";
    return 0;
}
