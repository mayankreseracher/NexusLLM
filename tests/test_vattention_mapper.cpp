// vAttention (arXiv:2405.04437, manifest id 1, Bucket 1):
// Proving test for virtual-memory-backed contiguous KV-cache mapping and on-demand growth (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>

using namespace nexus;

int main() {
    std::cout << "[Test] vAttention (arXiv:2405.04437, id 1) Virtual Mapper...\n";

    PagedKVCacheManager pool(/*total_blocks=*/16, /*num_layers=*/1, /*num_heads=*/1, /*head_dim=*/16);
    const size_t initial_free = pool.get_free_blocks_count();

    // 1. Default-off check
    {
        VAttentionVirtualMapper off_mapper;
        assert(!off_mapper.reserve_sequence(101, 20, pool));
        assert(pool.get_free_blocks_count() == initial_free);
    }

    // 2. Enabled: reserve 20 tokens (2 pages of 16) -> grow to 40 tokens (3 pages) -> release
    VAttentionConfig cfg;
    cfg.enabled = true;
    cfg.virtual_page_size = 16;
    cfg.max_virtual_tokens = 256;
    VAttentionVirtualMapper mapper(cfg);

    assert(mapper.reserve_sequence(101, 20, pool));
    assert(mapper.mapped_page_count(101) == 2);
    assert(pool.get_free_blocks_count() == initial_free - 2);
    assert(mapper.resolve_physical_block(101, 0) >= 0);
    assert(mapper.resolve_physical_block(101, 19) >= 0);
    assert(mapper.resolve_physical_block(101, 32) == -1);

    assert(mapper.grow_sequence(101, 40, pool));
    assert(mapper.mapped_page_count(101) == 3);
    assert(pool.get_free_blocks_count() == initial_free - 3);
    assert(mapper.resolve_physical_block(101, 35) >= 0);

    mapper.release_sequence(101, pool);
    assert(mapper.mapped_page_count(101) == 0);
    assert(pool.get_free_blocks_count() == initial_free);

    std::cout << "[PASS] vAttention (arXiv:2405.04437, id 1) passed!\n";
    return 0;
}
