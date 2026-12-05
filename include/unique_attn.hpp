#pragma once

#include "nexus_common.hpp"
#include "paged_cache.hpp"
#include "partition_manager.hpp"
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace nexus {

// Configuration for UNIQUE (arXiv:2605.27740):
// Universal Top-k Sparse Attention for Training-free Inference and Sparsity-aware Training.
struct UniqueConfig {
    size_t top_k_blocks = 8;           // Number of top-scoring KV pages to retain
    float std_offset_alpha = 1.0f;     // Weight alpha on per-dimension page key std-dev offset
    float soft_mask_temperature = 1.0f;// Temperature T for sparsity-aware sigmoid soft mask
    size_t recent_window_blocks = 1;   // Always retain trailing active blocks
    bool keep_sink_block = true;       // Always retain attention sink block_table[0]
};

// Per-page key summary statistics: mean vector mu_p and per-dimension std-dev sigma_p.
struct UniquePageStats {
    size_t token_count = 0;
    std::vector<float> key_mean; // [head_dim]
    std::vector<float> key_std;  // [head_dim]
};

// UNIQUE (arXiv:2605.27740) Training-Free Top-k Sparse Attention Indexer.
//
// Operates at KV-page granularity using offset-augmented page scoring:
//   score(q, p) = (dot(q, mu_p) + alpha * ||q * sigma_p||_2) / sqrt(head_dim)
// where mu_p is the page's mean key and sigma_p is its per-dimension key std-dev.
class UniqueSparseIndexer : public ISparseIndexer {
public:
    explicit UniqueSparseIndexer(const UniqueConfig& cfg = UniqueConfig{});

    // Build/update page mean & std-dev summary for a physical KV page.
    void index_block(
        size_t layer_idx,
        size_t kv_head_idx,
        int32_t page_id,
        PagedKVCacheManager& kv_mgr,
        size_t head_dim
    );

    // Build/update summaries for all pages in block_table.
    void index_blocks(
        size_t layer_idx,
        size_t kv_head_idx,
        const std::vector<int32_t>& block_table,
        PagedKVCacheManager& kv_mgr,
        size_t head_dim
    );

    // Score a single indexed page against query q_vec [head_dim].
    float score_page(
        const float* q_vec,
        size_t head_dim,
        size_t layer_idx,
        size_t kv_head_idx,
        int32_t page_id
    ) const;

    // Sparsity-aware training sigmoid soft-mask around the top-k score boundary tau_k.
    std::vector<float> compute_soft_masks(
        const std::vector<float>& page_scores,
        size_t top_k
    ) const;

    // Select top-k pages into a SparsityPartition (preserving sink & recent window).
    SparsityPartition select_top_k_pages(
        const float* q_vec,
        size_t head_dim,
        const std::vector<int32_t>& block_table,
        PagedKVCacheManager& kv_mgr,
        size_t layer_idx,
        size_t kv_head_idx
    );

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

    const UniquePageStats* get_page_stats(
        size_t layer_idx, size_t kv_head_idx, int32_t page_id) const;

    void set_config(const UniqueConfig& cfg) { cfg_ = cfg; }
    const UniqueConfig& config() const { return cfg_; }
    void clear();

private:
    static uint64_t make_key(size_t layer_idx, size_t kv_head_idx, int32_t page_id);

    UniqueConfig cfg_;
    std::unordered_map<uint64_t, UniquePageStats> page_stats_;
};

} // namespace nexus
