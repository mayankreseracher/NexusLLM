#pragma once

#include "nexus_common.hpp"
#include "paged_cache.hpp"
#include "partition_manager.hpp"
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace nexus {

// Configuration for SpecAttn (arXiv:2602.07223):
// Verification-guided sparse attention for speculative decoding.
struct SpecAttnConfig {
    float retention_ratio = 0.25f;   // Fraction of middle KV pages retained for draft phase
    size_t sink_pages = 1;           // Leading attention-sink pages always retained
    size_t recent_window_pages = 2;  // Trailing local-window pages always retained
    size_t min_pages = 4;            // Minimum total pages to retain when available
    float ema_alpha = 0.5f;          // EMA smoothing across consecutive verification rounds
};

// SpecAttn (arXiv:2602.07223) Verification-Guided Sparse KV Indexer.
//
// Usage in Nexus speculative decoding pipeline:
//   1. Verification phase (e.g. TransformerEngine::forward_speculative_verify):
//      After computing softmax attention weights over the full KV cache, aggregate
//      per-token weights into per-page scores via aggregate_page_attention_scores()
//      and call record_verification_attention(layer_idx, kv_head_idx, block_table, scores).
//   2. Draft phase:
//      Call select_draft_pages(layer_idx, kv_head_idx, block_table, cfg) to obtain a
//      SparsityPartition containing only sink + recent + top-verified critical pages.
class SpecAttnIndexer {
public:
    SpecAttnIndexer() = default;

    // Aggregate raw [num_queries x seq_len] softmax attention weights into per-page scores
    // (one score per physical block in block_table, using BLOCK_SIZE = 16 tokens/block).
    static std::vector<float> aggregate_page_attention_scores(
        const float* attn_weights,
        size_t num_queries,
        size_t seq_len,
        size_t num_blocks
    );

    // Record verification-stage attention importance per (layer, kv_head, page_id).
    void record_verification_attention(
        size_t layer_idx,
        size_t kv_head_idx,
        const std::vector<int32_t>& block_table,
        const std::vector<float>& page_scores,
        float ema_alpha = 0.5f
    );

    // Select critical KV pages for the draft phase using verification-guided scores.
    // Always retains sink_pages + recent_window_pages, plus top-scoring middle pages.
    SparsityPartition select_draft_pages(
        size_t layer_idx,
        size_t kv_head_idx,
        const std::vector<int32_t>& block_table,
        const SpecAttnConfig& cfg = SpecAttnConfig{}
    ) const;

    // Remove a freed/evicted physical page from tracked scores.
    void evict_page(int32_t page_id);

    // Clear all tracked verification scores.
    void reset();

    size_t tracked_page_count(size_t layer_idx, size_t kv_head_idx) const;

private:
    static uint64_t make_key(size_t layer_idx, size_t kv_head_idx) {
        return (static_cast<uint64_t>(layer_idx) << 32) | static_cast<uint64_t>(kv_head_idx);
    }

    // Map (layer, kv_head) -> (page_id -> EMA attention importance)
    std::unordered_map<uint64_t, std::unordered_map<int32_t, float>> page_scores_;
};

} // namespace nexus
