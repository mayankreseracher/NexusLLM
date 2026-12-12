// H2O Heavy-Hitter retention test (manifest paper id 3, arXiv:2306.14048;
// Bucket 1 / component paged_cache). Verifies cumulative-attention eviction in
// BucketedLRUCache and its MemoryPartition passthrough, plus the default-off
// regression: with heavy-hitter retention disabled, eviction stays pure LRU.
#include "partition_manager.hpp"
#include "paged_cache.hpp"
#include <iostream>
#include <cmath>
#include <cassert>
#include <limits>

using namespace nexus;

static void test_default_off_is_pure_lru() {
    std::cout << "\n[Subtest 1] Default-off: policy is LRU and recorded scores are ignored\n";
    BucketedLRUCache cache;
    assert(cache.get_eviction_policy() == EvictionPolicy::LRU);
    assert(!cache.is_heavy_hitter_enabled());

    cache.record_access(10, 1);
    cache.record_access(20, 1);
    cache.record_access(30, 1);
    // Even a huge cumulative score must not affect pure-LRU victim order.
    cache.record_attention_score(10, 10000.0f);
    assert(cache.heavy_hitter_score(10) == 10000.0);

    assert(cache.evict_next() == 10);
    assert(cache.evict_next() == 20);
    assert(cache.evict_next() == 30);
    std::cout << "  [PASS] LRU order [10, 20, 30] preserved with retention disabled\n";
}

static void test_heavy_hitter_eviction_order() {
    std::cout << "\n[Subtest 2] Heavy-hitter: coldest cumulative score evicted first\n";
    BucketedLRUCache cache;
    cache.set_heavy_hitter_enabled(true);
    assert(cache.is_heavy_hitter_enabled());
    assert(cache.get_eviction_policy() == EvictionPolicy::HEAVY_HITTER);

    cache.record_access(101, 1);
    cache.record_access(102, 1);
    cache.record_access(103, 1);
    // Same oldest bucket -> same-recency competition (mirrors TriAttention gate).
    cache.mark_evictable(101);
    cache.mark_evictable(102);
    cache.mark_evictable(103);

    // Cumulative scores: 101 = 50 (accumulated over two calls), 102 = 1, 103 = never recorded (0).
    cache.record_attention_score(101, 20.0f);
    cache.record_attention_score(101, 30.0f);
    cache.record_attention_score(102, 1.0f);
    assert(cache.heavy_hitter_score(101) == 50.0);
    assert(cache.heavy_hitter_score(102) == 1.0);
    assert(cache.heavy_hitter_score(103) == 0.0);

    int32_t v1 = cache.evict_next();
    int32_t v2 = cache.evict_next();
    int32_t v3 = cache.evict_next();
    std::cout << "  Eviction order: [" << v1 << ", " << v2 << ", " << v3 << "] (expected [103, 102, 101])\n";
    assert(v1 == 103 && "Never-attended (0.0) page must be evicted first");
    assert(v2 == 102 && "Lowest recorded cumulative score must be evicted second");
    assert(v3 == 101 && "Heavy-hitter page must be retained longest");

    // Victim bookkeeping: evicted blocks' scores are cleaned up.
    assert(cache.heavy_hitter_score(101) == 0.0);
    std::cout << "  [PASS] Heavy-hitter retained last; victim scores cleaned up\n";
}

static void test_pinned_blocks_skipped() {
    std::cout << "\n[Subtest 3] Heavy-hitter: pinned blocks are never victims\n";
    BucketedLRUCache cache;
    cache.set_heavy_hitter_enabled(true);

    cache.record_access(201, 1);
    cache.record_access(202, 1);
    cache.mark_evictable(201);
    cache.mark_evictable(202);
    cache.pin(201); // Coldest (no score) but pinned -> must be skipped
    cache.record_attention_score(202, 5.0f);

    assert(cache.evict_next() == 202);
    assert(cache.evict_next() == -1 && "No unpinned blocks must remain evictable");
    std::cout << "  [PASS] Pinned cold page skipped; unpinned warm page evicted\n";
}

static void test_remove_cleans_up() {
    std::cout << "\n[Subtest 4] remove() clears heavy-hitter tracking\n";
    BucketedLRUCache cache;
    cache.record_access(301, 1);
    cache.record_attention_score(301, 42.0f);
    assert(cache.heavy_hitter_score(301) == 42.0);
    cache.remove(301);
    assert(cache.heavy_hitter_score(301) == 0.0);
    assert(cache.size() == 0);
    std::cout << "  [PASS] Score erased on remove; cache empty\n";
}

static void test_memory_partition_integration() {
    std::cout << "\n[Subtest 5] MemoryPartition: shrink evicts cold pages, retains heavy hitter, no leaks\n";
    auto kv_mgr = std::make_shared<PagedKVCacheManager>(64, 2, 2, 64);
    const size_t total_before = kv_mgr->get_free_blocks_count();

    MemoryPartition part("hh-test", PartitionScope::SHARED_TENANT, 4, kv_mgr);
    part.enable_heavy_hitter_retention(true);
    assert(part.is_heavy_hitter_retention_enabled());

    auto blocks = part.allocate_blocks(4);
    assert(blocks.size() == 4);
    const int32_t heavy = blocks[0];
    // Distinct cumulative scores: heavy >> warmest cold page > other cold pages.
    part.record_block_attention(heavy, 100.0f);
    part.record_block_attention(heavy, 50.0f);
    part.record_block_attention(blocks[1], 1.0f);
    part.record_block_attention(blocks[2], 2.0f);
    part.record_block_attention(blocks[3], 3.0f);
    assert(part.heavy_hitter_score(heavy) == 150.0);

    // BucketedLRU is recency-bucket-first (score decides within a bucket; see
    // Subtest 2 for the pure score-discrimination proof). Refresh recency in
    // cold-to-heavy order so the heavy hitter sits in the newest bucket and
    // the two coldest pages are the first shrink victims.
    part.record_block_access(blocks[1], 1);
    part.record_block_access(blocks[2], 1);
    part.record_block_access(blocks[3], 1);
    part.record_block_access(heavy, 1);

    // Shrink buffering 4 -> 2: two coldest pages evicted, heavy hitter retained.
    // Evicted victims have their tracking erased (score reads back 0.0);
    // retained pages keep their recorded scores.
    part.resize_buffering(2);
    assert(part.get_allocated_count() == 2);
    assert(part.heavy_hitter_score(heavy) == 150.0 && "Heavy-hitter page must survive partition shrink");
    assert(part.heavy_hitter_score(blocks[3]) == 3.0 && "Warmest cold page must also survive");
    assert(part.heavy_hitter_score(blocks[1]) == 0.0 && "Coldest page must be evicted first");
    assert(part.heavy_hitter_score(blocks[2]) == 0.0 && "Second-coldest page must be evicted second");

    // Release everything still held: underlying pool must return to its initial free count (no leak).
    part.release_blocks(blocks);
    part.enable_heavy_hitter_retention(false);
    assert(kv_mgr->get_free_blocks_count() == total_before);
    std::cout << "  [PASS] Heavy hitter retained under shrink; pool free count restored (" << total_before << ")\n";
}

static void test_cross_bucket_heavy_hitter_retention() {
    std::cout << "\n[Subtest 6] Cross-bucket H2O: older heavy hitter retained over newer cold pages\n";
    BucketedLRUCache cache;
    cache.set_heavy_hitter_enabled(true);

    // Block 501 is accessed FIRST (oldest bucket), followed by 502 and 503 (newer buckets),
    // plus 504 (newest bucket, pinned mandatory recent window).
    cache.record_access(501, 1);
    cache.record_access(502, 1);
    cache.record_access(503, 1);
    cache.record_access(504, 1);
    cache.pin(504);

    cache.record_attention_score(501, 200.0f);
    cache.record_attention_score(502, 0.5f);
    // 503 stays at 0.0 (never attended)

    // Without cross-bucket H2O scan, bucket-first eviction would wrongly evict 501 first.
    assert(cache.evict_next() == 503 && "Newest unrecorded (0.0) block must be evicted before older heavy hitter");
    assert(cache.evict_next() == 502 && "Newer low-score (0.5) block must be evicted before older heavy hitter");
    assert(cache.evict_next() == 501 && "Older heavy-hitter (200.0) block must be retained until last");
    assert(cache.evict_next() == -1 && "Pinned recent window block must never be evicted");

    // Verify end-to-end with MemoryPartition natural allocation order (no recency spoofing).
    auto kv_mgr = std::make_shared<PagedKVCacheManager>(32, 2, 2, 64);
    const size_t free_before = kv_mgr->get_free_blocks_count();
    RequestBudget budget{1, 3}; // 1 mandatory recent page + 3 buffering pages
    MemoryPartition part("hh-cross-bucket", PartitionScope::SHARED_TENANT, budget, kv_mgr);
    part.enable_heavy_hitter_retention(true);

    auto blks = part.allocate_blocks(4); // blks[0] oldest, blks[3] newest & auto-pinned (mandatory=1)
    assert(blks.size() == 4);
    part.record_block_attention(blks[0], 250.0f);
    part.record_block_attention(blks[1], 1.5f);
    // blks[2] = 0.0f

    part.resize_buffering(1); // total budget becomes 2 -> evict blks[2] (0.0) and blks[1] (1.5)
    assert(part.get_allocated_count() == 2);
    assert(part.heavy_hitter_score(blks[0]) == 250.0 && "Older heavy hitter must survive shrink without recency refresh");
    assert(part.is_block_pinned(blks[3]) && "Mandatory recent block must remain pinned");

    part.release_blocks(blks);
    assert(kv_mgr->get_free_blocks_count() == free_before);
    std::cout << "  [PASS] Cross-bucket heavy hitter & mandatory recent window retained accurately\n";
}

static void test_nan_and_negative_score_guard() {
    std::cout << "\n[Subtest 7] NaN and negative attention scores are ignored safely\n";
    BucketedLRUCache cache;
    cache.set_heavy_hitter_enabled(true);

    cache.record_access(601, 1);
    cache.record_access(602, 1);
    cache.record_attention_score(601, 10.0f);
    cache.record_attention_score(601, std::numeric_limits<float>::quiet_NaN());
    cache.record_attention_score(601, std::numeric_limits<float>::infinity());
    cache.record_attention_score(601, -999.0f);
    assert(cache.heavy_hitter_score(601) == 10.0);

    // Cold block 602 (score 0.0) must be evicted first, and 601 remains evictable next.
    assert(cache.evict_next() == 602);
    assert(cache.evict_next() == 601);
    std::cout << "  [PASS] Non-finite and negative score updates rejected; eviction remains well-ordered\n";
}

int main() {
    std::cout << "================================================================================\n";
    std::cout << "[H2O Heavy-Hitter Eviction] arXiv:2306.14048 (manifest paper id 3)\n";
    std::cout << "================================================================================\n";

    test_default_off_is_pure_lru();
    test_heavy_hitter_eviction_order();
    test_pinned_blocks_skipped();
    test_remove_cleans_up();
    test_memory_partition_integration();
    test_cross_bucket_heavy_hitter_retention();
    test_nan_and_negative_score_guard();

    std::cout << "\n================================================================================\n";
    std::cout << "[SUCCESS] ALL HEAVY-HITTER EVICTION TESTS PASSED!\n";
    std::cout << "================================================================================\n";
    return 0;
}
