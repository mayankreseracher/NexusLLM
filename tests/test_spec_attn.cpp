#include "spec_attn.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "=================================================================\n";
    std::cout << " SpecAttn (arXiv:2602.07223) Verification Suite\n";
    std::cout << "=================================================================\n\n";

    SpecAttnIndexer indexer;

    // 1. Cold-start fallback: returns full block_table before any verification scores exist.
    std::vector<int32_t> block_table(16);
    std::iota(block_table.begin(), block_table.end(), 100); // physical page IDs 100..115
    SpecAttnConfig cfg;
    cfg.retention_ratio = 0.25f; // 4 pages out of 16
    cfg.sink_pages = 1;
    cfg.recent_window_pages = 2;
    cfg.min_pages = 4;

    SparsityPartition cold = indexer.select_draft_pages(0, 0, block_table, cfg);
    assert(cold.selected_page_ids == block_table);
    std::cout << "[PASS] Gate 1: Cold-start fallback retains full block_table (" << cold.selected_page_ids.size() << " pages)\n";

    // 2. Page-level aggregation from verification softmax weights [num_queries=2, seq_len=256].
    const size_t num_queries = 2;
    const size_t num_blocks = 16;
    const size_t seq_len = num_blocks * BLOCK_SIZE; // 256
    std::vector<float> attn_weights(num_queries * seq_len, 0.001f);

    // Inject high attention mass on middle block 7 (page ID 107) and block 11 (page ID 111)
    for (size_t q = 0; q < num_queries; ++q) {
        attn_weights[q * seq_len + 7 * BLOCK_SIZE + 3] = 0.45f;
        attn_weights[q * seq_len + 11 * BLOCK_SIZE + 9] = 0.30f;
    }

    std::vector<float> page_scores = SpecAttnIndexer::aggregate_page_attention_scores(
        attn_weights.data(), num_queries, seq_len, num_blocks
    );
    assert(page_scores.size() == num_blocks);
    assert(page_scores[7] > page_scores[11] && page_scores[11] > page_scores[5]);

    indexer.record_verification_attention(0, 0, block_table, page_scores, cfg.ema_alpha);
    assert(indexer.tracked_page_count(0, 0) == num_blocks);

    // Budget = ceil(0.25 * 16) = 4 pages: sink (100), top-1 mid (107), recent (114, 115)
    SparsityPartition p1 = indexer.select_draft_pages(0, 0, block_table, cfg);
    assert(p1.selected_page_ids.size() == 4);
    assert(p1.selected_page_ids[0] == 100);
    assert(p1.selected_page_ids[1] == 107);
    assert(p1.selected_page_ids[2] == 114);
    assert(p1.selected_page_ids[3] == 115);
    std::cout << "[PASS] Gate 2: Verification-guided selection retained sink(100), needle(107), recent(114,115)\n";

    // 3. EMA shift across verification rounds: block 11 becomes dominant over block 7.
    std::fill(attn_weights.begin(), attn_weights.end(), 0.001f);
    for (size_t q = 0; q < num_queries; ++q) {
        attn_weights[q * seq_len + 11 * BLOCK_SIZE + 2] = 0.85f;
    }
    std::vector<float> round2_scores = SpecAttnIndexer::aggregate_page_attention_scores(
        attn_weights.data(), num_queries, seq_len, num_blocks
    );
    indexer.record_verification_attention(0, 0, block_table, round2_scores, 0.2f);
    SparsityPartition p2 = indexer.select_draft_pages(0, 0, block_table, cfg);
    assert(p2.selected_page_ids.size() == 4);
    assert(p2.selected_page_ids[1] == 111);
    std::cout << "[PASS] Gate 3: Multi-round EMA adaptation shifted critical page from 107 -> 111\n";

    // 4. Eviction & reset cleanup
    indexer.evict_page(111);
    assert(indexer.tracked_page_count(0, 0) == num_blocks - 1);
    indexer.reset();
    assert(indexer.tracked_page_count(0, 0) == 0);
    std::cout << "[PASS] Gate 4: Page eviction & reset cleanup verified\n\n";
    std::cout << "[STATUS] SPEC_ATTN_VERIFIED\n";
    return 0;
}
