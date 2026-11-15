#include "paged_cache.hpp"
#include <iostream>
#include <cassert>
#include <vector>

int main() {
    std::cout << "[Validation Gate] Starting PagedKVCacheManager TSan & RAII Lease Validation..." << std::endl;

    constexpr size_t TOTAL_BLOCKS = 128;
    auto kv_mgr = std::make_shared<nexus::PagedKVCacheManager>(TOTAL_BLOCKS, 2, 4, 64);
    const size_t starting_free = kv_mgr->get_free_blocks_count();
    std::cout << "[Validation Gate] Initial free blocks: " << starting_free << std::endl;
    assert(starting_free == TOTAL_BLOCKS);

    // Seed the prefix cache with a known 32-token sequence (2 blocks of BLOCK_SIZE=16)
    std::vector<int32_t> prefix_tokens;
    prefix_tokens.reserve(32);
    for (int32_t i = 0; i < 32; ++i) {
        prefix_tokens.push_back(1000 + i);
    }

    auto seed_blocks = kv_mgr->allocate_blocks(2);
    assert(seed_blocks.size() == 2);
    kv_mgr->insert_prefix(prefix_tokens, seed_blocks);
    // Request that allocated seed_blocks completes and releases its reference
    kv_mgr->release_blocks(seed_blocks);

    const size_t baseline_free_blocks = kv_mgr->get_free_blocks_count();
    std::cout << "[Validation Gate] Baseline free blocks (after seeding prefix): " << baseline_free_blocks << std::endl;
    // 2 blocks are now retained by the prefix cache
    assert(baseline_free_blocks == TOTAL_BLOCKS - 2);

    // Validation Gate Test: loop { allocate N blocks -> match_prefix -> let lease go out of scope } x 10000 iterations
    constexpr int ITERATIONS = 10000;
    constexpr size_t N_ALLOC = 4;

    std::cout << "[Validation Gate] Executing " << ITERATIONS 
              << " iterations of (allocate " << N_ALLOC << " blocks -> match_prefix -> lease RAII release)..." << std::endl;

    for (int i = 0; i < ITERATIONS; ++i) {
        // 1. Allocate N blocks
        std::vector<int32_t> allocated = kv_mgr->allocate_blocks(N_ALLOC);
        assert(allocated.size() == N_ALLOC);

        {
            // 2. match_prefix returns BlockLease
            auto match_res = kv_mgr->match_prefix(prefix_tokens);
            assert(match_res.usable_token_count == 32);
            assert(match_res.lease.size() == 2);
            // 3. Lease goes out of scope here: RAII dtor releases matched blocks
        }

        // Release allocated blocks
        kv_mgr->release_blocks(allocated);
    }

    const size_t ending_free = kv_mgr->get_free_blocks_count();
    std::cout << "[Validation Gate] Final free blocks count: " << ending_free << std::endl;
    std::cout << "[Validation Gate] Expected free blocks count: " << baseline_free_blocks << std::endl;

    if (ending_free != baseline_free_blocks) {
        std::cerr << "[FAILED] Memory leak detected! Difference: " 
                  << (baseline_free_blocks - ending_free) << " blocks leaked!" << std::endl;
        return 1;
    }

    std::cout << "[SUCCESS] Free blocks exactly match: " << ending_free 
              << " == " << baseline_free_blocks << " after " << ITERATIONS << " iterations." << std::endl;

    // Additional check: rollback_sequence releases freed blocks & validates owner_id (Bug 3)
    {
        auto rb_blocks = kv_mgr->allocate_blocks(4, 999);
        assert(rb_blocks.size() == 4);
        assert(kv_mgr->get_free_blocks_count() == baseline_free_blocks - 4);

        // Test Bug 3: Reject rollback if sequence_owner_id == 0
        kv_mgr->rollback_sequence(rb_blocks, 18, 0);
        assert(kv_mgr->get_free_blocks_count() == baseline_free_blocks - 4); // Must be rejected

        // Test Bug 3: Reject rollback if any block is unowned (owner_id == 0)
        auto* unowned_blk = kv_mgr->get_block(rb_blocks[0]);
        unowned_blk->owner_id = 0;
        kv_mgr->rollback_sequence(rb_blocks, 18, 999);
        assert(kv_mgr->get_free_blocks_count() == baseline_free_blocks - 4); // Must be rejected
        unowned_blk->owner_id = 999; // restore owner

        // Test Bug 3: Reject rollback on mismatched owner
        kv_mgr->rollback_sequence(rb_blocks, 18, 888);
        assert(kv_mgr->get_free_blocks_count() == baseline_free_blocks - 4); // Must be rejected

        // Roll back to 18 tokens with valid owner (requires 2 blocks of 16 tokens; 2 blocks freed)
        kv_mgr->rollback_sequence(rb_blocks, 18, 999);
        assert(kv_mgr->get_free_blocks_count() == baseline_free_blocks - 2);

        // Release remaining 2 blocks
        kv_mgr->release_blocks({rb_blocks[0], rb_blocks[1]});
        assert(kv_mgr->get_free_blocks_count() == baseline_free_blocks);
        std::cout << "[SUCCESS] rollback_sequence freed blocks & owner validation verified." << std::endl;
    }

    // Bug 1 Unit Test: Overlapping-prefix split test
    // insert [A×16,B×16], then [A×16,C×16], then release both sequences. Assert free count returns to baseline exactly.
    {
        std::cout << "[Validation Gate] Starting Overlapping-Prefix Split Test (Bug 1)..." << std::endl;
        constexpr size_t TEST_TOTAL_BLOCKS = 64;
        auto split_mgr = std::make_shared<nexus::PagedKVCacheManager>(TEST_TOTAL_BLOCKS, 1, 1, 64);
        const size_t split_baseline = split_mgr->get_free_blocks_count();
        assert(split_baseline == TEST_TOTAL_BLOCKS);

        // Sequence 1: [A×16, B×16] (32 tokens)
        std::vector<int32_t> seq1_tokens;
        seq1_tokens.reserve(32);
        for (int i = 0; i < 16; ++i) seq1_tokens.push_back(100); // A×16
        for (int i = 0; i < 16; ++i) seq1_tokens.push_back(200); // B×16

        auto seq1_blocks = split_mgr->allocate_blocks(2, 101);
        assert(seq1_blocks.size() == 2);
        split_mgr->insert_prefix(seq1_tokens, seq1_blocks);

        // Sequence 2: [A×16, C×16] (32 tokens)
        std::vector<int32_t> seq2_tokens;
        seq2_tokens.reserve(32);
        for (int i = 0; i < 16; ++i) seq2_tokens.push_back(100); // A×16
        for (int i = 0; i < 16; ++i) seq2_tokens.push_back(300); // C×16

        auto seq2_extra = split_mgr->allocate_blocks(1, 102);
        assert(seq2_extra.size() == 1);
        std::vector<int32_t> seq2_blocks = {seq1_blocks[0], seq2_extra[0]}; // [b0, b2]

        // Insert sequence 2: splits edge at common_len=16
        // Shared-prefix block b0 is assigned ONLY to split_node and retained for the new path
        // The new leaf gets only blocks[1..end] (b2)
        split_mgr->insert_prefix(seq2_tokens, seq2_blocks);

        // Release both sequences
        split_mgr->release_blocks(seq1_blocks);
        split_mgr->release_blocks(seq2_blocks);

        // Release tree
        split_mgr->clear_prefix_cache();

        const size_t split_final = split_mgr->get_free_blocks_count();
        std::cout << "[Validation Gate] Overlapping split final free: " << split_final 
                  << " (expected baseline: " << split_baseline << ")" << std::endl;
        assert(split_final == split_baseline);
        std::cout << "[SUCCESS] Overlapping-prefix split test passed with exact baseline recovery!" << std::endl;
    }

    // Bug 2 Unit Test: Partial-block non-retention check
    {
        std::cout << "[Validation Gate] Starting Partial-Block Non-Retention Test (Bug 2)..." << std::endl;
        constexpr size_t P_BLOCKS = 32;
        auto partial_mgr = std::make_shared<nexus::PagedKVCacheManager>(P_BLOCKS, 1, 1, 64);
        const size_t p_baseline = partial_mgr->get_free_blocks_count();

        // Insert 32 tokens (2 full blocks)
        std::vector<int32_t> tokens(32);
        for (int i = 0; i < 32; ++i) tokens[i] = 500 + i;
        auto blocks = partial_mgr->allocate_blocks(2, 201);
        partial_mgr->insert_prefix(tokens, blocks);
        partial_mgr->release_blocks(blocks);

        // Query with 24 matching tokens (1 full block of 16 + 8 partial tokens)
        std::vector<int32_t> query_tokens(tokens.begin(), tokens.begin() + 24);
        auto p_res = partial_mgr->match_prefix(query_tokens);

        assert(p_res.matched_tokens == 24);
        assert(p_res.usable_token_count == 16); // Must be rounded down to 16
        assert(p_res.lease.size() == 1);         // Only 1 block in lease
        assert(p_res.lease.ids()[0] == blocks[0]);

        // Let lease destruct
        p_res = {0, 0, nexus::BlockLease(partial_mgr.get(), {})};

        partial_mgr->clear_prefix_cache();
        assert(partial_mgr->get_free_blocks_count() == p_baseline);
        std::cout << "[SUCCESS] Partial-block non-retention test passed!" << std::endl;
    }

    return 0;
}
