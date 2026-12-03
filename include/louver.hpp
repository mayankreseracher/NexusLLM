#pragma once

#include "nexus_common.hpp"
#include "paged_cache.hpp"
#include "partition_manager.hpp"
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace nexus {

// Configuration for Louver (arXiv:2605.06763):
// Halfspace range-search sparse attention indexer (<q, k> >= tau) with zero false negatives.
struct LouverConfig {
    size_t num_subspaces = 4;       // Number of contiguous key subspaces S (head_dim % S == 0)
    float threshold_tau = 0.0f;     // Halfspace dot-product threshold tau
    bool verify_exact_keys = true;  // Verify surviving bounding balls against exact <q, k> >= tau
};

// Per-page subspace bounding-ball summary: (center c_{p,s}, radius R_{p,s}) for s in [0, S).
struct LouverPageBall {
    size_t num_subspaces = 0;
    size_t sub_dim = 0;
    size_t token_count = 0;
    std::vector<float> centroids; // [num_subspaces * sub_dim]
    std::vector<float> radii;     // [num_subspaces]
};

// Louver (arXiv:2605.06763) Halfspace Range-Search Sparse KV Indexer.
//
// Usage in Nexus sparse attention pipeline:
//   1. Index KV pages on write/prefill:
//      louver.index_block(layer_idx, kv_head_idx, page_id, kv_mgr, head_dim);
//   2. Query-time halfspace range search (<q, k> >= tau) with zero false negatives:
//      auto part = louver.range_search_halfspace(
//          q_vec, head_dim, tau, block_table, kv_mgr, layer_idx, kv_head_idx, recent_window_blocks);
//   3. Or drop-in via ISparseIndexer::index_query(...).
class LouverIndexer : public ISparseIndexer {
public:
    explicit LouverIndexer(const LouverConfig& cfg = LouverConfig{});

    // Build/update the subspace bounding balls for a physical KV page.
    void index_block(
        size_t layer_idx,
        size_t kv_head_idx,
        int32_t page_id,
        PagedKVCacheManager& kv_mgr,
        size_t head_dim
    );

    // Build/update bounding balls for all pages in block_table.
    void index_blocks(
        size_t layer_idx,
        size_t kv_head_idx,
        const std::vector<int32_t>& block_table,
        PagedKVCacheManager& kv_mgr,
        size_t head_dim
    );

    // Exact halfspace range search: returns all pages containing at least one key
    // satisfying <q, k> >= tau (plus recent_window_blocks), with zero false negatives.
    SparsityPartition range_search_halfspace(
        const float* query_vec,
        size_t head_dim,
        float tau,
        const std::vector<int32_t>& block_table,
        PagedKVCacheManager& kv_mgr,
        size_t layer_idx,
        size_t kv_head_idx,
        size_t recent_window_blocks = 1
    );

    // ISparseIndexer drop-in interface: derives adaptive tau from retention_ratio
    // over upper bounds when cfg_.threshold_tau is not directly enforced.
    SparsityPartition index_query(
        uint32_t query_token_id,
        const float* query_vec,
        size_t head_dim,
        const std::vector<int32_t>& block_table,
        PagedKVCacheManager& kv_mgr,
        size_t layer_idx,
        size_t kv_head_idx,
        float retention_ratio,
        size_t recent_window_blocks
    ) override;

    void evict_page(int32_t page_id);
    void reset();

    uint64_t total_pages_checked() const { return total_pages_checked_; }
    uint64_t pruned_by_bound() const { return pruned_by_bound_; }

private:
    static uint64_t make_key(size_t layer_idx, size_t kv_head_idx) {
        return (static_cast<uint64_t>(layer_idx) << 32) | static_cast<uint64_t>(kv_head_idx);
    }

    float compute_upper_bound(
        const LouverPageBall& ball,
        const float* query_vec,
        const std::vector<float>& q_sub_norms
    ) const;

    LouverConfig cfg_;
    std::unordered_map<uint64_t, std::unordered_map<int32_t, LouverPageBall>> index_;
    uint64_t total_pages_checked_ = 0;
    uint64_t pruned_by_bound_ = 0;
};

} // namespace nexus
