#include "unique_attn.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace nexus {

UniqueSparseIndexer::UniqueSparseIndexer(const UniqueConfig& cfg) : cfg_(cfg) {}

uint64_t UniqueSparseIndexer::make_key(
    size_t layer_idx, size_t kv_head_idx, int32_t page_id) {
    uint64_t l = static_cast<uint64_t>(layer_idx & 0xFFFF);
    uint64_t h = static_cast<uint64_t>(kv_head_idx & 0xFFFF);
    uint64_t p = static_cast<uint64_t>(static_cast<uint32_t>(page_id));
    return (l << 48) | (h << 32) | p;
}

void UniqueSparseIndexer::clear() {
    page_stats_.clear();
}

const UniquePageStats* UniqueSparseIndexer::get_page_stats(
    size_t layer_idx, size_t kv_head_idx, int32_t page_id) const {
    auto it = page_stats_.find(make_key(layer_idx, kv_head_idx, page_id));
    return (it != page_stats_.end()) ? &it->second : nullptr;
}

void UniqueSparseIndexer::index_block(
    size_t layer_idx,
    size_t kv_head_idx,
    int32_t page_id,
    PagedKVCacheManager& kv_mgr,
    size_t head_dim) {
    KVBlock* blk = kv_mgr.get_block(page_id);
    if (!blk || !blk->key_data || blk->tokens_occupied == 0 || head_dim == 0) {
        return;
    }

    size_t n_tokens = std::min<size_t>(blk->tokens_occupied, BLOCK_SIZE);
    size_t num_kv_heads = kv_mgr.get_num_heads();
    if (kv_head_idx >= num_kv_heads) {
        return;
    }

    size_t layer_stride = num_kv_heads * BLOCK_SIZE * head_dim;
    const float* k_base = blk->key_data + layer_idx * layer_stride + kv_head_idx * BLOCK_SIZE * head_dim;

    UniquePageStats stats;
    stats.token_count = n_tokens;
    stats.key_mean.assign(head_dim, 0.0f);
    stats.key_std.assign(head_dim, 0.0f);

    float inv_n = 1.0f / static_cast<float>(n_tokens);
    for (size_t t = 0; t < n_tokens; ++t) {
        const float* k_t = k_base + t * head_dim;
        for (size_t d = 0; d < head_dim; ++d) {
            stats.key_mean[d] += k_t[d];
        }
    }
    for (size_t d = 0; d < head_dim; ++d) {
        stats.key_mean[d] *= inv_n;
    }

    for (size_t t = 0; t < n_tokens; ++t) {
        const float* k_t = k_base + t * head_dim;
        for (size_t d = 0; d < head_dim; ++d) {
            float diff = k_t[d] - stats.key_mean[d];
            stats.key_std[d] += diff * diff;
        }
    }
    for (size_t d = 0; d < head_dim; ++d) {
        stats.key_std[d] = std::sqrt(stats.key_std[d] * inv_n);
    }

    page_stats_[make_key(layer_idx, kv_head_idx, page_id)] = std::move(stats);
}

void UniqueSparseIndexer::index_blocks(
    size_t layer_idx,
    size_t kv_head_idx,
    const std::vector<int32_t>& block_table,
    PagedKVCacheManager& kv_mgr,
    size_t head_dim) {
    for (int32_t page_id : block_table) {
        index_block(layer_idx, kv_head_idx, page_id, kv_mgr, head_dim);
    }
}

float UniqueSparseIndexer::score_page(
    const float* q_vec,
    size_t head_dim,
    size_t layer_idx,
    size_t kv_head_idx,
    int32_t page_id) const {
    if (!q_vec || head_dim == 0) {
        return 0.0f;
    }
    const UniquePageStats* stats = get_page_stats(layer_idx, kv_head_idx, page_id);
    if (!stats || stats->key_mean.size() < head_dim || stats->key_std.size() < head_dim) {
        return 0.0f;
    }

    float dot_mean = 0.0f;
    float weighted_std_sq = 0.0f;
    for (size_t d = 0; d < head_dim; ++d) {
        float qd = q_vec[d];
        dot_mean += qd * stats->key_mean[d];
        float q_sigma = qd * stats->key_std[d];
        weighted_std_sq += q_sigma * q_sigma;
    }

    float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    return (dot_mean + cfg_.std_offset_alpha * std::sqrt(weighted_std_sq)) * inv_sqrt_d;
}

std::vector<float> UniqueSparseIndexer::compute_soft_masks(
    const std::vector<float>& page_scores,
    size_t top_k) const {
    std::vector<float> masks(page_scores.size(), 1.0f);
    if (page_scores.empty() || top_k == 0 || top_k >= page_scores.size()) {
        return masks;
    }

    std::vector<float> sorted_scores = page_scores;
    std::nth_element(
        sorted_scores.begin(),
        sorted_scores.begin() + (top_k - 1),
        sorted_scores.end(),
        std::greater<float>());
    float tau_k = sorted_scores[top_k - 1];
    float temp = std::max(cfg_.soft_mask_temperature, 1e-5f);

    for (size_t i = 0; i < page_scores.size(); ++i) {
        float z = (page_scores[i] - tau_k) / temp;
        z = std::clamp(z, -30.0f, 30.0f);
        masks[i] = 1.0f / (1.0f + std::exp(-z));
    }
    return masks;
}

SparsityPartition UniqueSparseIndexer::select_top_k_pages(
    const float* q_vec,
    size_t head_dim,
    const std::vector<int32_t>& block_table,
    PagedKVCacheManager& kv_mgr,
    size_t layer_idx,
    size_t kv_head_idx) {
    float ratio = block_table.empty()
        ? 1.0f
        : static_cast<float>(cfg_.top_k_blocks) / static_cast<float>(block_table.size());
    return index_query(
        0, q_vec, head_dim, block_table, kv_mgr, layer_idx, kv_head_idx, ratio, cfg_.recent_window_blocks);
}

SparsityPartition UniqueSparseIndexer::index_query(
    uint32_t query_token_id,
    const float* query_vec,
    size_t head_dim,
    const std::vector<int32_t>& block_table,
    PagedKVCacheManager& kv_mgr,
    size_t layer_idx,
    size_t kv_head_idx,
    float retention_ratio,
    size_t recent_window_blocks) {
    SparsityPartition part;
    part.query_token_id = query_token_id;

    if (block_table.empty()) {
        return part;
    }

    size_t top_k_blocks = cfg_.top_k_blocks;
    if (retention_ratio > 0.0f && retention_ratio < 1.0f) {
        size_t from_ratio = static_cast<size_t>(
            std::ceil(retention_ratio * static_cast<float>(block_table.size())));
        if (top_k_blocks == 0 || from_ratio < top_k_blocks) {
            top_k_blocks = std::max<size_t>(1, from_ratio);
        }
    }

    if (top_k_blocks == 0 || top_k_blocks >= block_table.size()) {
        part.selected_page_ids = block_table;
        return part;
    }

    std::unordered_set<int32_t> must_keep;
    if (cfg_.keep_sink_block) {
        must_keep.insert(block_table.front());
    }
    size_t recent = std::min(recent_window_blocks, block_table.size());
    for (size_t i = block_table.size() - recent; i < block_table.size(); ++i) {
        must_keep.insert(block_table[i]);
    }

    std::vector<std::pair<float, size_t>> candidates;
    candidates.reserve(block_table.size());
    for (size_t idx = 0; idx < block_table.size(); ++idx) {
        int32_t pid = block_table[idx];
        if (!get_page_stats(layer_idx, kv_head_idx, pid)) {
            index_block(layer_idx, kv_head_idx, pid, kv_mgr, head_dim);
        }
        if (must_keep.count(pid)) {
            continue;
        }
        float s = score_page(query_vec, head_dim, layer_idx, kv_head_idx, pid);
        candidates.emplace_back(s, idx);
    }

    std::stable_sort(candidates.begin(), candidates.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    std::vector<bool> keep_mask(block_table.size(), false);
    size_t selected_count = 0;
    for (size_t idx = 0; idx < block_table.size(); ++idx) {
        if (must_keep.count(block_table[idx])) {
            keep_mask[idx] = true;
            ++selected_count;
        }
    }

    for (const auto& [score, idx] : candidates) {
        if (selected_count >= top_k_blocks) {
            break;
        }
        keep_mask[idx] = true;
        part.score_threshold = score;
        ++selected_count;
    }

    part.selected_page_ids.reserve(selected_count);
    for (size_t idx = 0; idx < block_table.size(); ++idx) {
        if (keep_mask[idx]) {
            part.selected_page_ids.push_back(block_table[idx]);
        }
    }
    return part;
}

} // namespace nexus
