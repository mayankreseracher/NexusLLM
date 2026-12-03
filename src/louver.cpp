#include "louver.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace nexus {

LouverIndexer::LouverIndexer(const LouverConfig& cfg) : cfg_(cfg) {
    if (cfg_.num_subspaces == 0) cfg_.num_subspaces = 1;
}

void LouverIndexer::index_block(
    size_t layer_idx,
    size_t kv_head_idx,
    int32_t page_id,
    PagedKVCacheManager& kv_mgr,
    size_t head_dim
) {
    KVBlock* blk = kv_mgr.get_block(page_id);
    if (!blk || !blk->key_data || blk->tokens_occupied == 0 || head_dim == 0) return;

    const size_t n_tokens = std::min(blk->tokens_occupied, BLOCK_SIZE);
    const size_t num_layers = kv_mgr.get_num_layers();
    const size_t num_heads = kv_mgr.get_num_heads();
    if (layer_idx >= num_layers || kv_head_idx >= num_heads) return;

    size_t S = cfg_.num_subspaces;
    if (head_dim % S != 0) S = 1;
    const size_t sub_dim = head_dim / S;

    const size_t stride = num_heads * BLOCK_SIZE * head_dim;
    const float* k_base = blk->key_data + (layer_idx * stride) + (kv_head_idx * BLOCK_SIZE * head_dim);

    LouverPageBall ball;
    ball.num_subspaces = S;
    ball.sub_dim = sub_dim;
    ball.token_count = n_tokens;
    ball.centroids.assign(head_dim, 0.0f);
    ball.radii.assign(S, 0.0f);

    // 1. Compute centroid per subspace
    for (size_t t = 0; t < n_tokens; ++t) {
        const float* k_t = k_base + t * head_dim;
        for (size_t d = 0; d < head_dim; ++d) {
            ball.centroids[d] += k_t[d];
        }
    }
    const float inv_n = 1.0f / static_cast<float>(n_tokens);
    for (float& c : ball.centroids) c *= inv_n;

    // 2. Compute exact enclosing ball radius R_{p,s} = max_{k in page} ||k_s - c_{p,s}||_2
    for (size_t t = 0; t < n_tokens; ++t) {
        const float* k_t = k_base + t * head_dim;
        for (size_t s = 0; s < S; ++s) {
            const size_t off = s * sub_dim;
            float dist_sq = 0.0f;
            for (size_t j = 0; j < sub_dim; ++j) {
                const float diff = k_t[off + j] - ball.centroids[off + j];
                dist_sq += diff * diff;
            }
            const float r = std::sqrt(dist_sq);
            if (r > ball.radii[s]) ball.radii[s] = r;
        }
    }

    index_[make_key(layer_idx, kv_head_idx)][page_id] = std::move(ball);
}

void LouverIndexer::index_blocks(
    size_t layer_idx,
    size_t kv_head_idx,
    const std::vector<int32_t>& block_table,
    PagedKVCacheManager& kv_mgr,
    size_t head_dim
) {
    for (int32_t pid : block_table) {
        index_block(layer_idx, kv_head_idx, pid, kv_mgr, head_dim);
    }
}

float LouverIndexer::compute_upper_bound(
    const LouverPageBall& ball,
    const float* query_vec,
    const std::vector<float>& q_sub_norms
) const {
    float upper = 0.0f;
    for (size_t s = 0; s < ball.num_subspaces; ++s) {
        const size_t off = s * ball.sub_dim;
        float dot_c = 0.0f;
        for (size_t j = 0; j < ball.sub_dim; ++j) {
            dot_c += query_vec[off + j] * ball.centroids[off + j];
        }
        upper += dot_c + q_sub_norms[s] * ball.radii[s];
    }
    return upper;
}

SparsityPartition LouverIndexer::range_search_halfspace(
    const float* query_vec,
    size_t head_dim,
    float tau,
    const std::vector<int32_t>& block_table,
    PagedKVCacheManager& kv_mgr,
    size_t layer_idx,
    size_t kv_head_idx,
    size_t recent_window_blocks
) {
    SparsityPartition part;
    part.score_threshold = tau;
    const size_t total = block_table.size();
    if (!query_vec || total == 0 || head_dim == 0) return part;

    size_t S = cfg_.num_subspaces;
    if (head_dim % S != 0) S = 1;
    const size_t sub_dim = head_dim / S;

    std::vector<float> q_sub_norms(S, 0.0f);
    for (size_t s = 0; s < S; ++s) {
        const size_t off = s * sub_dim;
        float nsq = 0.0f;
        for (size_t j = 0; j < sub_dim; ++j) {
            nsq += query_vec[off + j] * query_vec[off + j];
        }
        q_sub_norms[s] = std::sqrt(nsq);
    }

    auto& head_map = index_[make_key(layer_idx, kv_head_idx)];
    const size_t recent_start = (total > recent_window_blocks) ? (total - recent_window_blocks) : 0;
    const size_t num_heads = kv_mgr.get_num_heads();
    const size_t stride = num_heads * BLOCK_SIZE * head_dim;

    for (size_t i = 0; i < total; ++i) {
        const int32_t pid = block_table[i];
        if (i >= recent_start) {
            part.selected_page_ids.push_back(pid);
            continue;
        }

        total_pages_checked_++;
        auto it = head_map.find(pid);
        if (it == head_map.end()) {
            index_block(layer_idx, kv_head_idx, pid, kv_mgr, head_dim);
            it = head_map.find(pid);
        }

        if (it == head_map.end()) {
            part.selected_page_ids.push_back(pid);
            continue;
        }

        // Exact Cauchy-Schwarz halfspace intersection check: U(q, B_p) >= tau
        const float upper = compute_upper_bound(it->second, query_vec, q_sub_norms);
        if (upper + 1e-5f < tau) {
            pruned_by_bound_++;
            continue;
        }

        if (!cfg_.verify_exact_keys) {
            part.selected_page_ids.push_back(pid);
            continue;
        }

        const KVBlock* blk = kv_mgr.get_block(pid);
        if (!blk || !blk->key_data) {
            part.selected_page_ids.push_back(pid);
            continue;
        }
        const size_t n_tokens = std::min(blk->tokens_occupied, BLOCK_SIZE);
        const float* k_base = blk->key_data + (layer_idx * stride) + (kv_head_idx * BLOCK_SIZE * head_dim);
        bool hit = false;
        for (size_t t = 0; t < n_tokens; ++t) {
            const float* k_t = k_base + t * head_dim;
            float dot = 0.0f;
            for (size_t d = 0; d < head_dim; ++d) dot += query_vec[d] * k_t[d];
            if (dot >= tau) {
                hit = true;
                break;
            }
        }
        if (hit) {
            part.selected_page_ids.push_back(pid);
        }
    }

    return part;
}

SparsityPartition LouverIndexer::index_query(
    uint32_t query_token_id,
    const float* query_vec,
    size_t head_dim,
    const std::vector<int32_t>& block_table,
    PagedKVCacheManager& kv_mgr,
    size_t layer_idx,
    size_t kv_head_idx,
    float retention_ratio,
    size_t recent_window_blocks
) {
    const size_t total = block_table.size();
    if (!query_vec || total == 0 || head_dim == 0) {
        SparsityPartition empty_part;
        empty_part.query_token_id = query_token_id;
        return empty_part;
    }

    // Derive adaptive halfspace threshold tau from upper-bound quantile matching retention_ratio
    size_t S = cfg_.num_subspaces;
    if (head_dim % S != 0) S = 1;
    const size_t sub_dim = head_dim / S;

    std::vector<float> q_sub_norms(S, 0.0f);
    for (size_t s = 0; s < S; ++s) {
        const size_t off = s * sub_dim;
        float nsq = 0.0f;
        for (size_t j = 0; j < sub_dim; ++j) nsq += query_vec[off + j] * query_vec[off + j];
        q_sub_norms[s] = std::sqrt(nsq);
    }

    auto& head_map = index_[make_key(layer_idx, kv_head_idx)];
    const size_t recent_start = (total > recent_window_blocks) ? (total - recent_window_blocks) : 0;
    std::vector<float> upper_bounds;
    upper_bounds.reserve(recent_start);
    for (size_t i = 0; i < recent_start; ++i) {
        const int32_t pid = block_table[i];
        auto it = head_map.find(pid);
        if (it == head_map.end()) {
            index_block(layer_idx, kv_head_idx, pid, kv_mgr, head_dim);
            it = head_map.find(pid);
        }
        if (it != head_map.end()) {
            upper_bounds.push_back(compute_upper_bound(it->second, query_vec, q_sub_norms));
        }
    }

    float tau = cfg_.threshold_tau;
    if (!upper_bounds.empty()) {
        const float clamped = std::clamp(retention_ratio, 0.0f, 1.0f);
        const size_t keep = std::max<size_t>(1, static_cast<size_t>(std::ceil(clamped * static_cast<float>(upper_bounds.size()))));
        const size_t kth = (keep >= upper_bounds.size()) ? (upper_bounds.size() - 1) : (keep - 1);
        std::nth_element(upper_bounds.begin(), upper_bounds.begin() + kth, upper_bounds.end(), std::greater<float>());
        tau = upper_bounds[kth];
    }

    SparsityPartition part = range_search_halfspace(
        query_vec, head_dim, tau, block_table, kv_mgr, layer_idx, kv_head_idx, recent_window_blocks);
    part.query_token_id = query_token_id;
    return part;
}

void LouverIndexer::evict_page(int32_t page_id) {
    for (auto& kv : index_) {
        kv.second.erase(page_id);
    }
}

void LouverIndexer::reset() {
    index_.clear();
    total_pages_checked_ = 0;
    pruned_by_bound_ = 0;
}

} // namespace nexus
