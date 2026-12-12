// Bounded-Cache Transformer (arXiv:2411.15785, manifest id 9, Bucket 1):
// Proving test for predefined fixed-capacity KV cache ring buffer (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>

using namespace nexus;

int main() {
    std::cout << "[Test] Bounded-Cache Transformer (arXiv:2411.15785, id 9)...\n";

    // 1. Default-off check
    {
        BoundedKVRingBuffer off_buf;
        assert(!off_buf.append_token(1));
    }

    // 2. Enabled: max_capacity=4, append 10 tokens -> size stays 4
    BoundedCacheConfig cfg;
    cfg.enabled = true;
    cfg.max_capacity = 4;
    BoundedKVRingBuffer buf(cfg);

    for (int32_t t = 0; t < 10; ++t) {
        assert(buf.append_token(t));
        assert(buf.size() <= 4);
    }
    assert(buf.size() == 4);

    std::cout << "[PASS] Bounded-Cache Transformer (arXiv:2411.15785, id 9) passed!\n";
    return 0;
}
