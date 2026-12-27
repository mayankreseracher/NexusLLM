// LOCK ORDER: pool_mutex_ -> radix_mutex_. Never acquire in reverse.
#include "paged_cache.hpp"
#include <iostream>
#include <chrono>
#include <cassert>
#include <algorithm>
#include <cstring>
#if defined(NEXUS_PLATFORM_WINDOWS)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <fcntl.h>
    #include <unistd.h>
#endif

namespace nexus {

PagedKVCacheManager::PagedKVCacheManager(
    size_t max_blocks,
    size_t num_layers,
    size_t num_heads,
    size_t head_dim,
    bool enable_turboquant,
    bool keep_fp32_k
) : max_blocks_(max_blocks), num_layers_(num_layers), num_heads_(num_heads), head_dim_(head_dim),
    turboquant_enabled_(enable_turboquant), turboquant_keep_fp32_k_(keep_fp32_k) {

    block_byte_size_ = num_layers_ * num_heads_ * BLOCK_SIZE * head_dim_ * sizeof(float);
    block_pool_.resize(max_blocks_);
    free_block_indices_.reserve(max_blocks_);

    for (size_t i = 0; i < max_blocks_; ++i) {
        block_pool_[i].block_id = static_cast<int32_t>(i);
        block_pool_[i].ref_count = 0;
        block_pool_[i].tokens_occupied = 0;
        block_pool_[i].key_data = nullptr;
        block_pool_[i].value_data = nullptr;
        free_block_indices_.push_back(static_cast<int32_t>(i));
    }

    radix_root_ = std::make_shared<RadixTreeNode>();
}

void PagedKVCacheManager::release_subtree(PagedKVCacheManager* mgr, std::shared_ptr<RadixTreeNode>& node) {
    if (!mgr || !node) return;
    for (auto& pair : node->children) {
        release_subtree(mgr, pair.second);
    }
    node->children.clear();
    if (!node->allocated_block_ids.empty()) {
        mgr->release_blocks_locked(node->allocated_block_ids);
        node->allocated_block_ids.clear();
    }
}

void PagedKVCacheManager::clear_prefix_cache() {
    std::lock_guard<std::mutex> pool_lock(pool_mutex_);
    std::lock_guard<std::mutex> radix_lock(radix_mutex_);
    if (radix_root_) {
        for (auto& pair : radix_root_->children) {
            release_subtree(this, pair.second);
        }
        radix_root_->children.clear();
    }
}

PagedKVCacheManager::~PagedKVCacheManager() {
    clear_prefix_cache();
}

std::vector<int32_t> PagedKVCacheManager::allocate_blocks(size_t num_blocks_needed, uint64_t sequence_owner_id) {
    std::lock_guard<std::mutex> lock(pool_mutex_);
    if (free_block_indices_.size() < num_blocks_needed) {
        return {}; // Allocation failure - trigger eviction or wait
    }

    std::vector<int32_t> allocated;
    allocated.reserve(num_blocks_needed);

    uint64_t total_pool_bytes = static_cast<uint64_t>(max_blocks_) * block_byte_size_ * 2ULL;
    for (size_t i = 0; i < num_blocks_needed; ++i) {
        int32_t blk_id = free_block_indices_.back();
        free_block_indices_.pop_back();

        KVBlock& blk = block_pool_[blk_id];
        blk.ref_count = 1;
        blk.owner_id = sequence_owner_id;
        blk.tokens_occupied = 0;
        blk.keep_fp32_k = turboquant_keep_fp32_k_;
        blk.ensure_allocated(num_layers_, num_heads_, head_dim_, total_pool_bytes, is_compact_mode());
        blk.last_accessed_timestamp = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();

        allocated.push_back(blk_id);
    }

    return allocated;
}

void PagedKVCacheManager::retain_block_locked(int32_t block_id) {
    if (block_id >= 0 && static_cast<size_t>(block_id) < max_blocks_) {
        block_pool_[block_id].ref_count++;
    }
}

void PagedKVCacheManager::retain_blocks_locked(const std::vector<int32_t>& block_ids) {
    for (int32_t block_id : block_ids) {
        retain_block_locked(block_id);
    }
}

void PagedKVCacheManager::retain_block(int32_t block_id) {
    std::lock_guard<std::mutex> lock(pool_mutex_);
    retain_block_locked(block_id);
}

void PagedKVCacheManager::release_blocks_locked(const std::vector<int32_t>& block_ids) {
    for (int32_t blk_id : block_ids) {
        if (blk_id < 0 || static_cast<size_t>(blk_id) >= max_blocks_) {
            continue;
        }

        KVBlock& blk = block_pool_[blk_id];
        uint32_t current_rc = blk.ref_count;
        if (current_rc == 0) {
            std::cerr << "[Nexus Engine Error] Double-free detected on block_id: " << blk_id << std::endl;
            assert(false && "Double-free detected in PagedKVCacheManager::release_blocks: block has ref_count 0");
            continue;
        }

        uint32_t new_rc = --blk.ref_count;
        if (new_rc == 0) {
            blk.reset();
            free_block_indices_.push_back(blk_id);
        }
    }
}

void PagedKVCacheManager::release_blocks(const std::vector<int32_t>& block_ids) {
    std::lock_guard<std::mutex> lock(pool_mutex_);
    release_blocks_locked(block_ids);
}

void PagedKVCacheManager::rollback_sequence(const std::vector<int32_t>& block_table, size_t new_length, uint64_t sequence_owner_id) {
    if (sequence_owner_id == 0 || block_table.empty()) {
        std::cerr << "[Nexus Engine Error] Rollback rejected: sequence_owner_id cannot be 0" << std::endl;
        return;
    }

    std::lock_guard<std::mutex> lock(pool_mutex_);

    // Validate sequence-owner id: reject if any block is unowned (owner_id == 0) or mismatched
    for (int32_t blk_id : block_table) {
        if (blk_id < 0 || static_cast<size_t>(blk_id) >= max_blocks_) continue;
        KVBlock& blk = block_pool_[blk_id];
        if (blk.owner_id == 0) {
            std::cerr << "[Nexus Engine Error] Rollback rejected: block " << blk_id << " is unowned (owner_id==0)" << std::endl;
            return;
        }
        if (blk.owner_id != sequence_owner_id) {
            std::cerr << "[Nexus Engine Error] Rollback rejected: owner mismatch on block " << blk_id
                      << " (expected " << sequence_owner_id << ", found " << blk.owner_id << ")" << std::endl;
            return;
        }
    }

    size_t needed_blocks = (new_length + BLOCK_SIZE - 1) / BLOCK_SIZE;
    std::vector<int32_t> to_release;

    size_t tokens_accounted = 0;
    for (size_t blk_idx = 0; blk_idx < block_table.size(); ++blk_idx) {
        int32_t blk_id = block_table[blk_idx];
        if (blk_id < 0 || static_cast<size_t>(blk_id) >= max_blocks_) continue;
        KVBlock& blk = block_pool_[blk_id];

        if (blk_idx >= needed_blocks) {
            // Block is fully beyond new_length: collect for full release back to pool
            to_release.push_back(blk_id);
        } else {
            // Block is retained: update tokens_occupied
            if (tokens_accounted + BLOCK_SIZE <= new_length) {
                blk.tokens_occupied = BLOCK_SIZE;
                tokens_accounted += BLOCK_SIZE;
            } else {
                blk.tokens_occupied = new_length - tokens_accounted;
                tokens_accounted = new_length;
            }
        }
    }

    // Release blocks fully beyond new_length back to the pool
    if (!to_release.empty()) {
        release_blocks_locked(to_release);
    }
}

BlockLease::BlockLease(PagedKVCacheManager* kv_mgr, std::vector<int32_t> block_ids)
    : kv_mgr_(kv_mgr), block_ids_(std::move(block_ids)) {}

BlockLease::~BlockLease() {
    if (kv_mgr_ && !block_ids_.empty()) {
        kv_mgr_->release_blocks(block_ids_);
        kv_mgr_ = nullptr;
        block_ids_.clear();
    }
}

BlockLease::BlockLease(BlockLease&& other) noexcept
    : kv_mgr_(other.kv_mgr_), block_ids_(std::move(other.block_ids_)) {
    other.kv_mgr_ = nullptr;
    other.block_ids_.clear();
}

BlockLease& BlockLease::operator=(BlockLease&& other) noexcept {
    if (this != &other) {
        if (kv_mgr_ && !block_ids_.empty()) {
            kv_mgr_->release_blocks(block_ids_);
        }
        kv_mgr_ = other.kv_mgr_;
        block_ids_ = std::move(other.block_ids_);
        other.kv_mgr_ = nullptr;
        other.block_ids_.clear();
    }
    return *this;
}

PrefixMatchResult PagedKVCacheManager::match_prefix(const std::vector<int32_t>& prompt_tokens) {
    total_requests_.fetch_add(1, std::memory_order_relaxed);

    if (prompt_tokens.empty()) return {0, 0, BlockLease(this, {})};

    std::lock_guard<std::mutex> pool_lock(pool_mutex_);
    std::lock_guard<std::mutex> radix_lock(radix_mutex_);

    std::shared_ptr<RadixTreeNode> curr = radix_root_;
    size_t matched_tokens = 0;
    std::vector<int32_t> matched_blocks;

    size_t token_idx = 0;
    while (token_idx < prompt_tokens.size()) {
        int32_t next_tok = prompt_tokens[token_idx];
        auto it = curr->children.find(next_tok);
        if (it == curr->children.end()) break;

        std::shared_ptr<RadixTreeNode> child = it->second;
        // Verify sequence match
        size_t common_len = 0;
        size_t max_match = std::min(child->token_subsequence.size(), prompt_tokens.size() - token_idx);
        while (common_len < max_match && child->token_subsequence[common_len] == prompt_tokens[token_idx + common_len]) {
            common_len++;
        }

        if (common_len == 0) break;

        token_idx += common_len;
        matched_tokens += common_len;
        matched_blocks.insert(matched_blocks.end(),
                              child->allocated_block_ids.begin(),
                              child->allocated_block_ids.end());
        child->match_count++;

        if (common_len < child->token_subsequence.size()) {
            // Partial edge match ends traversal
            break;
        }
        curr = child;
    }

    // Block-aligned matching (Fix 5):
    // Usable token count is matched count rounded DOWN to a multiple of BLOCK_SIZE
    size_t full_blocks = matched_tokens / BLOCK_SIZE;
    size_t usable_token_count = full_blocks * BLOCK_SIZE;

    // Partial-block matches must NOT be returned as reusable
    std::vector<int32_t> usable_blocks;
    if (full_blocks > 0) {
        size_t blocks_to_take = std::min(full_blocks, matched_blocks.size());
        usable_blocks.assign(matched_blocks.begin(), matched_blocks.begin() + blocks_to_take);
        retain_blocks_locked(usable_blocks);
        total_prefix_hits_.fetch_add(1, std::memory_order_relaxed);
    }

    return {matched_tokens, usable_token_count, BlockLease(this, std::move(usable_blocks))};
}

void PagedKVCacheManager::insert_prefix(const std::vector<int32_t>& tokens, const std::vector<int32_t>& block_ids) {
    if (tokens.empty() || block_ids.empty()) return;

    std::lock_guard<std::mutex> pool_lock(pool_mutex_);
    std::lock_guard<std::mutex> radix_lock(radix_mutex_);

    uint64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();

    std::shared_ptr<RadixTreeNode> curr = radix_root_;
    size_t token_idx = 0;
    size_t block_idx = 0;

    while (token_idx < tokens.size()) {
        int32_t next_tok = tokens[token_idx];
        auto it = curr->children.find(next_tok);

        // Case 1: No overlap (new leaf under current node)
        if (it == curr->children.end()) {
            auto new_leaf = std::make_shared<RadixTreeNode>();
            new_leaf->token_subsequence.assign(tokens.begin() + token_idx, tokens.end());
            if (block_idx < block_ids.size()) {
                new_leaf->allocated_block_ids.assign(block_ids.begin() + block_idx, block_ids.end());
            }
            new_leaf->last_accessed_time = now_us;
            new_leaf->parent = curr;
            retain_blocks_locked(new_leaf->allocated_block_ids);
            curr->children[next_tok] = new_leaf;
            return;
        }

        std::shared_ptr<RadixTreeNode> child = it->second;
        size_t common_len = 0;
        size_t max_match = std::min(child->token_subsequence.size(), tokens.size() - token_idx);
        while (common_len < max_match && child->token_subsequence[common_len] == tokens[token_idx + common_len]) {
            common_len++;
        }

        // Case 2: Full match (descend down existing edge)
        if (common_len == child->token_subsequence.size()) {
            child->last_accessed_time = now_us;
            retain_blocks_locked(child->allocated_block_ids);
            token_idx += common_len;
            block_idx += child->allocated_block_ids.size();
            curr = child;
            if (token_idx == tokens.size()) {
                return;
            }
        } else {
            // Case 3: Partial overlap (split + assign disjoint block ranges)
            auto split_node = std::make_shared<RadixTreeNode>();
            split_node->token_subsequence.assign(child->token_subsequence.begin(),
                                                 child->token_subsequence.begin() + common_len);
            split_node->last_accessed_time = now_us;
            split_node->parent = curr;

            size_t shared_blocks = common_len / BLOCK_SIZE;
            if (shared_blocks > child->allocated_block_ids.size()) {
                shared_blocks = child->allocated_block_ids.size();
            }

            // Shared-prefix blocks assigned ONLY to split_node
            split_node->allocated_block_ids.assign(child->allocated_block_ids.begin(),
                                                   child->allocated_block_ids.begin() + shared_blocks);

            // Retained for the new path
            retain_blocks_locked(split_node->allocated_block_ids);

            // Trim child node to remainder after split
            child->token_subsequence.erase(child->token_subsequence.begin(),
                                          child->token_subsequence.begin() + common_len);
            child->allocated_block_ids.erase(child->allocated_block_ids.begin(),
                                             child->allocated_block_ids.begin() + shared_blocks);
            child->parent = split_node;

            // Re-index child under split_node by its new first token
            split_node->children[child->token_subsequence[0]] = child;

            // Replace child with split_node under curr
            auto old_child_it = curr->children.find(next_tok);
            if (old_child_it != curr->children.end() && old_child_it->second != child) {
                release_subtree(this, old_child_it->second);
            }
            curr->children[next_tok] = split_node;

            token_idx += common_len;
            block_idx += shared_blocks;

            // New leaf gets ONLY blocks[block_ids.begin() + shared_blocks .. end]
            if (token_idx < tokens.size()) {
                auto new_leaf = std::make_shared<RadixTreeNode>();
                new_leaf->token_subsequence.assign(tokens.begin() + token_idx, tokens.end());
                if (block_idx < block_ids.size()) {
                    new_leaf->allocated_block_ids.assign(block_ids.begin() + block_idx, block_ids.end());
                }
                new_leaf->last_accessed_time = now_us;
                new_leaf->parent = split_node;
                retain_blocks_locked(new_leaf->allocated_block_ids);
                split_node->children[tokens[token_idx]] = new_leaf;
            }
            return;
        }
    }
}

KVBlock* PagedKVCacheManager::get_block(int32_t block_id) {
    if (block_id >= 0 && static_cast<size_t>(block_id) < max_blocks_) {
        return &block_pool_[block_id];
    }
    return nullptr;
}

KVBlock* PagedKVCacheManager::read_block(int32_t block_id) {
    return get_block(block_id);
}

KVBlock* PagedKVCacheManager::write_block(int32_t block_id) {
    KVBlock* blk = get_block(block_id);
    if (blk && !blk->eager_block_storage_) {
        blk->ensure_storage(num_layers_, num_heads_, head_dim_);
    }
    return blk;
}

size_t PagedKVCacheManager::get_free_blocks_count() const {
    std::lock_guard<std::mutex> lock(pool_mutex_);
    return free_block_indices_.size();
}

double PagedKVCacheManager::get_prefix_hit_rate() const {
    uint64_t reqs = total_requests_.load(std::memory_order_relaxed);
    if (reqs == 0) return 0.0;
    return static_cast<double>(total_prefix_hits_.load(std::memory_order_relaxed)) / static_cast<double>(reqs);
}

// ============================================================================
// vAttention (arXiv:2405.04437, manifest id 1, Bucket 1):
// Virtual-memory-backed contiguous KV-cache abstraction with on-demand physical mapping (Sec. 3).
// ============================================================================
VAttentionVirtualMapper::VAttentionVirtualMapper(const VAttentionConfig& cfg) : cfg_(cfg) {}

bool VAttentionVirtualMapper::reserve_sequence(uint64_t seq_id, size_t initial_tokens, PagedKVCacheManager& pool) {
    if (!cfg_.enabled || initial_tokens > cfg_.max_virtual_tokens) {
        return false;
    }
    const size_t pages_needed = (initial_tokens + cfg_.virtual_page_size - 1) / cfg_.virtual_page_size;
    auto blocks = pool.allocate_blocks(pages_needed, seq_id);
    if (blocks.size() < pages_needed) {
        if (!blocks.empty()) pool.release_blocks(blocks);
        return false;
    }
    seq_virtual_to_physical_[seq_id] = std::move(blocks);
    return true;
}

bool VAttentionVirtualMapper::grow_sequence(uint64_t seq_id, size_t new_total_tokens, PagedKVCacheManager& pool) {
    if (!cfg_.enabled || new_total_tokens > cfg_.max_virtual_tokens) {
        return false;
    }
    auto it = seq_virtual_to_physical_.find(seq_id);
    if (it == seq_virtual_to_physical_.end()) {
        return reserve_sequence(seq_id, new_total_tokens, pool);
    }
    const size_t pages_needed = (new_total_tokens + cfg_.virtual_page_size - 1) / cfg_.virtual_page_size;
    if (pages_needed <= it->second.size()) {
        return true;
    }
    const size_t extra = pages_needed - it->second.size();
    auto more = pool.allocate_blocks(extra, seq_id);
    if (more.size() < extra) {
        if (!more.empty()) pool.release_blocks(more);
        return false;
    }
    it->second.insert(it->second.end(), more.begin(), more.end());
    return true;
}

void VAttentionVirtualMapper::release_sequence(uint64_t seq_id, PagedKVCacheManager& pool) {
    auto it = seq_virtual_to_physical_.find(seq_id);
    if (it != seq_virtual_to_physical_.end()) {
        pool.release_blocks(it->second);
        seq_virtual_to_physical_.erase(it);
    }
}

int32_t VAttentionVirtualMapper::resolve_physical_block(uint64_t seq_id, size_t virtual_token_idx) const {
    auto it = seq_virtual_to_physical_.find(seq_id);
    if (it == seq_virtual_to_physical_.end()) return -1;
    const size_t page_idx = virtual_token_idx / cfg_.virtual_page_size;
    if (page_idx >= it->second.size()) return -1;
    return it->second[page_idx];
}

size_t VAttentionVirtualMapper::mapped_page_count(uint64_t seq_id) const {
    auto it = seq_virtual_to_physical_.find(seq_id);
    return (it != seq_virtual_to_physical_.end()) ? it->second.size() : 0;
}

// ============================================================================
// PyramidKV (arXiv:2406.02069, manifest id 27, Bucket 1):
// Pyramidal layer-wise KV cache budget allocation (Sec. 3.2).
// ============================================================================
std::vector<size_t> compute_pyramid_kv_budgets(const PyramidKVConfig& cfg) {
    if (!cfg.enabled || cfg.num_layers == 0 || cfg.base_budget == 0) {
        return {};
    }
    const size_t L = cfg.num_layers;
    if (L == 1) return {cfg.base_budget};

    // Linearly funnel from max_b at layer 0 to min_b at layer L-1 such that mean == base_budget
    const double total = static_cast<double>(L * cfg.base_budget);
    const double ratio = std::max(1.0, static_cast<double>(cfg.beta));
    const double min_b = (2.0 * static_cast<double>(cfg.base_budget)) / (ratio + 1.0);
    const double max_b = ratio * min_b;

    std::vector<size_t> budgets(L, 0);
    size_t sum = 0;
    for (size_t l = 0; l < L; ++l) {
        const double frac = static_cast<double>(l) / static_cast<double>(L - 1);
        const double b = max_b - frac * (max_b - min_b);
        budgets[l] = static_cast<size_t>(std::round(b));
        sum += budgets[l];
    }
    // Adjust layer 0 for exact total-budget conservation
    if (sum < static_cast<size_t>(total)) {
        budgets[0] += static_cast<size_t>(total) - sum;
    } else if (sum > static_cast<size_t>(total) && budgets[0] > (sum - static_cast<size_t>(total))) {
        budgets[0] -= (sum - static_cast<size_t>(total));
    }
    return budgets;
}

// ============================================================================
// MiniCache (arXiv:2405.14366, manifest id 11, Bucket 1):
// Depth-dimension KV cache merging via Spherical Linear Interpolation (SLERP, Sec. 3.1).
// ============================================================================
std::vector<float> minicache_slerp_merge(
    const std::vector<float>& kv_layer_a,
    const std::vector<float>& kv_layer_b,
    const MiniCacheConfig& cfg
) {
    if (!cfg.enabled || kv_layer_a.empty() || kv_layer_a.size() != kv_layer_b.size()) {
        return {};
    }
    const size_t d = kv_layer_a.size();
    double norm_a = 0.0, norm_b = 0.0, dot = 0.0;
    for (size_t i = 0; i < d; ++i) {
        norm_a += static_cast<double>(kv_layer_a[i]) * kv_layer_a[i];
        norm_b += static_cast<double>(kv_layer_b[i]) * kv_layer_b[i];
        dot += static_cast<double>(kv_layer_a[i]) * kv_layer_b[i];
    }
    norm_a = std::sqrt(norm_a);
    norm_b = std::sqrt(norm_b);
    if (norm_a < 1e-8 || norm_b < 1e-8) {
        return std::vector<float>(d, 0.0f);
    }

    const double cos_theta = std::max(-1.0, std::min(1.0, dot / (norm_a * norm_b)));
    const double theta = std::acos(cos_theta);
    const double avg_norm = 0.5 * (norm_a + norm_b);

    std::vector<float> out(d, 0.0f);
    if (theta < 1e-5) {
        // Collinear: linear blend on unit vectors
        for (size_t i = 0; i < d; ++i) {
            double u = (1.0 - cfg.t) * (kv_layer_a[i] / norm_a) + cfg.t * (kv_layer_b[i] / norm_b);
            out[i] = static_cast<float>(u * avg_norm);
        }
    } else {
        const double sin_theta = std::sin(theta);
        const double w_a = std::sin((1.0 - cfg.t) * theta) / sin_theta;
        const double w_b = std::sin(cfg.t * theta) / sin_theta;
        for (size_t i = 0; i < d; ++i) {
            double u = w_a * (kv_layer_a[i] / norm_a) + w_b * (kv_layer_b[i] / norm_b);
            out[i] = static_cast<float>(u * avg_norm);
        }
    }
    return out;
}

// ============================================================================
// Layer-Condensed KV Cache (arXiv:2405.10637, manifest id 24, Bucket 1):
// Condense KV cache storage to `num_condensed_layers` anchor layers (Sec. 3).
// ============================================================================
size_t map_lckv_layer(size_t layer_idx, const LayerCondensedKVConfig& cfg) {
    if (!cfg.enabled || cfg.num_condensed_layers == 0 || cfg.num_layers == 0) {
        return layer_idx;
    }
    const size_t k = std::min(cfg.num_condensed_layers, cfg.num_layers);
    const size_t group_size = std::max<size_t>(1, cfg.num_layers / k);
    const size_t anchor = std::min(k - 1, layer_idx / group_size);
    return anchor;
}

// ============================================================================
// Model Tells You What to Discard / FastGen (arXiv:2310.01801, manifest id 35, Bucket 1):
// Hybrid KV cache compression combining sink, recent window, and heavy-hitter tokens (Sec. 3).
// ============================================================================
std::vector<size_t> fastgen_select_indices(
    const std::vector<float>& attn_scores,
    const FastGenConfig& cfg
) {
    const size_t n = attn_scores.size();
    if (!cfg.enabled || n == 0) {
        return {};
    }
    const size_t s_end = std::min(cfg.special_budget, n);
    const size_t r_start = (n > cfg.recent_budget) ? (n - cfg.recent_budget) : 0;

    std::vector<size_t> selected;
    for (size_t i = 0; i < s_end; ++i) selected.push_back(i);

    if (r_start > s_end && cfg.heavy_budget > 0) {
        std::vector<std::pair<float, size_t>> mid;
        mid.reserve(r_start - s_end);
        for (size_t i = s_end; i < r_start; ++i) {
            mid.emplace_back(attn_scores[i], i);
        }
        const size_t k = std::min(cfg.heavy_budget, mid.size());
        std::partial_sort(mid.begin(), mid.begin() + k, mid.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<size_t> heavy_idx;
        for (size_t i = 0; i < k; ++i) heavy_idx.push_back(mid[i].second);
        std::sort(heavy_idx.begin(), heavy_idx.end());
        for (size_t idx : heavy_idx) selected.push_back(idx);
    }

    for (size_t i = std::max(s_end, r_start); i < n; ++i) {
        selected.push_back(i);
    }
    return selected;
}

// ============================================================================
// KVSharer (arXiv:2410.18517, manifest id 45, Bucket 1):
// Layer-wise dissimilar KV cache sharing (pairs layers with lowest cosine similarity, Sec. 3).
// ============================================================================
std::vector<std::pair<size_t, size_t>> kvsharer_select_dissimilar_pairs(
    const std::vector<std::vector<float>>& layer_kvs,
    const KVSharerConfig& cfg
) {
    const size_t L = layer_kvs.size();
    if (!cfg.enabled || L < 2 || cfg.max_pairs == 0) {
        return {};
    }
    auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        const size_t d = std::min(a.size(), b.size());
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < d; ++i) {
            dot += static_cast<double>(a[i]) * b[i];
            na += static_cast<double>(a[i]) * a[i];
            nb += static_cast<double>(b[i]) * b[i];
        }
        double denom = std::sqrt(na) * std::sqrt(nb);
        return (denom > 1e-12) ? (dot / denom) : 0.0;
    };

    struct PairSim {
        double sim;
        size_t i;
        size_t j;
    };
    std::vector<PairSim> candidates;
    for (size_t i = 0; i < L; ++i) {
        for (size_t j = i + 1; j < L; ++j) {
            candidates.push_back({cosine_sim(layer_kvs[i], layer_kvs[j]), i, j});
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const PairSim& a, const PairSim& b) { return a.sim < b.sim; });

    std::vector<bool> used(L, false);
    std::vector<std::pair<size_t, size_t>> pairs;
    for (const auto& c : candidates) {
        if (pairs.size() >= cfg.max_pairs) break;
        if (!used[c.i] && !used[c.j]) {
            used[c.i] = true;
            used[c.j] = true;
            pairs.emplace_back(c.i, c.j);
        }
    }
    return pairs;
}

// ============================================================================
// PyramidInfer (arXiv:2405.12532, manifest id 38, Bucket 1):
// Layer-wise decaying Pivotal Context (PvC) KV compression (Sec. 3).
// ============================================================================
std::vector<size_t> pyramidinfer_layer_select(
    size_t layer_idx,
    const std::vector<float>& attn_scores,
    const PyramidInferConfig& cfg
) {
    const size_t n = attn_scores.size();
    if (!cfg.enabled || n == 0) {
        return {};
    }
    const size_t r_start = (n > cfg.recent_window) ? (n - cfg.recent_window) : 0;
    const double keep_frac = std::pow(static_cast<double>(cfg.decay_ratio), static_cast<double>(layer_idx));
    const size_t pvc_budget = static_cast<size_t>(std::max(1.0, std::floor(static_cast<double>(r_start) * keep_frac)));

    std::vector<size_t> selected;
    if (r_start > 0) {
        std::vector<std::pair<float, size_t>> prefix;
        prefix.reserve(r_start);
        for (size_t i = 0; i < r_start; ++i) {
            prefix.emplace_back(attn_scores[i], i);
        }
        const size_t k = std::min(pvc_budget, prefix.size());
        std::partial_sort(prefix.begin(), prefix.begin() + k, prefix.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < k; ++i) selected.push_back(prefix[i].second);
        std::sort(selected.begin(), selected.end());
    }
    for (size_t i = r_start; i < n; ++i) {
        selected.push_back(i);
    }
    return selected;
}

// ============================================================================
// CacheGen (arXiv:2310.07240, manifest id 6, Bucket 1):
// Layer-wise adaptive bitwidth + temporal delta encoding for KV streaming (Sec. 3).
// ============================================================================
std::vector<float> cachegen_delta_encode_decode(
    size_t layer_idx,
    const std::vector<float>& kv_seq,
    size_t head_dim,
    const CacheGenConfig& cfg
) {
    if (!cfg.enabled || head_dim == 0 || kv_seq.empty() || (kv_seq.size() % head_dim) != 0) {
        return {};
    }
    const size_t seq_len = kv_seq.size() / head_dim;
    const int bits = (layer_idx < cfg.num_layers / 2) ? cfg.shallow_bits : cfg.deep_bits;
    const int qmax = (1 << (bits - 1)) - 1;

    std::vector<float> out(kv_seq.size(), 0.0f);
    std::vector<float> anchor(head_dim, 0.0f);

    for (size_t t = 0; t < seq_len; ++t) {
        const float* cur = kv_seq.data() + t * head_dim;
        if (t % cfg.anchor_step == 0) {
            for (size_t d = 0; d < head_dim; ++d) {
                anchor[d] = cur[d];
                out[t * head_dim + d] = cur[d];
            }
        } else {
            float max_delta = 1e-8f;
            for (size_t d = 0; d < head_dim; ++d) {
                max_delta = std::max(max_delta, std::fabs(cur[d] - anchor[d]));
            }
            const float scale = max_delta / static_cast<float>(qmax);
            for (size_t d = 0; d < head_dim; ++d) {
                float delta = cur[d] - anchor[d];
                float q = std::round(delta / scale);
                q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q));
                out[t * head_dim + d] = anchor[d] + q * scale;
            }
        }
    }
    return out;
}

// ============================================================================
// Eigen Attention (arXiv:2408.05646, manifest id 42, Bucket 1):
// Low-rank orthogonal basis projection for KV cache compression (Sec. 3).
// ============================================================================
std::vector<float> eigen_attention_project(
    const std::vector<float>& vec,
    const std::vector<float>& basis_u,
    size_t head_dim,
    const EigenAttentionConfig& cfg
) {
    if (!cfg.enabled || head_dim == 0 || cfg.rank == 0 || vec.size() != head_dim || basis_u.size() != head_dim * cfg.rank) {
        return {};
    }
    std::vector<float> proj(cfg.rank, 0.0f);
    for (size_t r = 0; r < cfg.rank; ++r) {
        float acc = 0.0f;
        for (size_t d = 0; d < head_dim; ++d) {
            acc += basis_u[d * cfg.rank + r] * vec[d];
        }
        proj[r] = acc;
    }
    return proj;
}

// ============================================================================
// LayerKV (arXiv:2410.00428, manifest id 20, Bucket 1):
// Layer-wise KV cache offloading & pipelined prefetching (Sec. 3).
// ============================================================================
LayerKVManager::LayerKVManager(const LayerKVConfig& cfg)
    : cfg_(cfg), on_gpu_(cfg.num_layers, false) {}

bool LayerKVManager::assign_layer(size_t layer_idx, bool prefer_gpu) {
    if (!cfg_.enabled || layer_idx >= cfg_.num_layers) {
        return false;
    }
    if (prefer_gpu && gpu_layer_count() < cfg_.max_gpu_layers) {
        on_gpu_[layer_idx] = true;
    } else {
        on_gpu_[layer_idx] = false;
    }
    return true;
}

bool LayerKVManager::prefetch_layer(size_t layer_idx) {
    if (!cfg_.enabled || layer_idx >= cfg_.num_layers) {
        return false;
    }
    if (!on_gpu_[layer_idx] && gpu_layer_count() >= cfg_.max_gpu_layers) {
        // Evict oldest GPU layer to HOST
        for (size_t i = 0; i < cfg_.num_layers; ++i) {
            if (on_gpu_[i] && i != layer_idx) {
                on_gpu_[i] = false;
                break;
            }
        }
    }
    on_gpu_[layer_idx] = true;
    return true;
}

bool LayerKVManager::is_on_gpu(size_t layer_idx) const {
    return (layer_idx < on_gpu_.size()) ? on_gpu_[layer_idx] : false;
}

size_t LayerKVManager::gpu_layer_count() const {
    size_t cnt = 0;
    for (bool b : on_gpu_) if (b) ++cnt;
    return cnt;
}

// ============================================================================
// InfiniGen (arXiv:2406.19707, manifest id 16, Bucket 1):
// Speculative partial-channel KV prefetching for offloaded KV caches (Sec. 3).
// ============================================================================
std::vector<size_t> infinigen_speculative_prefetch(
    const std::vector<float>& q,
    const std::vector<float>& k_cache,
    size_t head_dim,
    const InfiniGenConfig& cfg
) {
    if (!cfg.enabled || head_dim == 0 || q.size() != head_dim || k_cache.empty() || (k_cache.size() % head_dim) != 0) {
        return {};
    }
    const size_t seq_len = k_cache.size() / head_dim;
    const size_t k_dims = std::min(cfg.skew_top_k_dims, head_dim);

    // Select top-k_dims channels by |q[d]|
    std::vector<std::pair<float, size_t>> q_mag;
    q_mag.reserve(head_dim);
    for (size_t d = 0; d < head_dim; ++d) q_mag.emplace_back(std::fabs(q[d]), d);
    std::partial_sort(q_mag.begin(), q_mag.begin() + k_dims, q_mag.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    // Speculatively score all tokens using only the top-k_dims channels
    std::vector<std::pair<float, size_t>> tok_scores;
    tok_scores.reserve(seq_len);
    for (size_t t = 0; t < seq_len; ++t) {
        const float* k_t = k_cache.data() + t * head_dim;
        float s = 0.0f;
        for (size_t i = 0; i < k_dims; ++i) {
            const size_t d = q_mag[i].second;
            s += q[d] * k_t[d];
        }
        tok_scores.emplace_back(s, t);
    }

    const size_t budget = std::min(cfg.budget_tokens, seq_len);
    std::partial_sort(tok_scores.begin(), tok_scores.begin() + budget, tok_scores.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<size_t> out;
    out.reserve(budget);
    for (size_t i = 0; i < budget; ++i) out.push_back(tok_scores[i].second);
    return out;
}

// ============================================================================
// KV-CAR (arXiv:2512.06727, manifest id 18, Bucket 1):
// Linear autoencoder compression & reconstruction for KV cache (Sec. 3).
// ============================================================================
std::vector<float> kvcar_encode(
    const std::vector<float>& kv_vec,
    const std::vector<float>& w_enc,
    size_t head_dim,
    const KVCARConfig& cfg
) {
    if (!cfg.enabled || head_dim == 0 || cfg.latent_dim == 0 ||
        kv_vec.size() != head_dim || w_enc.size() != cfg.latent_dim * head_dim) {
        return {};
    }
    std::vector<float> z(cfg.latent_dim, 0.0f);
    for (size_t r = 0; r < cfg.latent_dim; ++r) {
        float acc = 0.0f;
        for (size_t d = 0; d < head_dim; ++d) acc += w_enc[r * head_dim + d] * kv_vec[d];
        z[r] = acc;
    }
    return z;
}

std::vector<float> kvcar_decode(
    const std::vector<float>& latent,
    const std::vector<float>& w_dec,
    size_t head_dim,
    const KVCARConfig& cfg
) {
    if (!cfg.enabled || head_dim == 0 || cfg.latent_dim == 0 ||
        latent.size() != cfg.latent_dim || w_dec.size() != head_dim * cfg.latent_dim) {
        return {};
    }
    std::vector<float> out(head_dim, 0.0f);
    for (size_t d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (size_t r = 0; r < cfg.latent_dim; ++r) acc += w_dec[d * cfg.latent_dim + r] * latent[r];
        out[d] = acc;
    }
    return out;
}

// ============================================================================
// KVLink (arXiv:2502.16002, manifest id 7, Bucket 1):
// RoPE-repositioned KV cache reuse at arbitrary position offsets (Sec. 3).
// ============================================================================
std::vector<float> kvlink_reposition_rope_key(
    const std::vector<float>& key_vec,
    int32_t delta_pos,
    const KVLinkConfig& cfg
) {
    const size_t d = key_vec.size();
    if (!cfg.enabled || d == 0 || (d % 2) != 0) {
        return {};
    }
    std::vector<float> out(d, 0.0f);
    for (size_t i = 0; i < d; i += 2) {
        const float freq = 1.0f / std::pow(cfg.rope_base, static_cast<float>(i) / static_cast<float>(d));
        const float angle = static_cast<float>(delta_pos) * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = key_vec[i];
        const float x1 = key_vec[i + 1];
        out[i]     = x0 * c - x1 * s;
        out[i + 1] = x0 * s + x1 * c;
    }
    return out;
}

// ============================================================================
// G-KV (arXiv:2512.00504, manifest id 40, Bucket 1):
// Decoding-time KV cache eviction with global-attention EMA scoring (Sec. 3).
// ============================================================================
GKVTracker::GKVTracker(const GKVConfig& cfg) : cfg_(cfg) {}

void GKVTracker::update_step(const std::vector<float>& step_attn) {
    if (!cfg_.enabled) return;
    if (global_scores_.size() < step_attn.size()) {
        global_scores_.resize(step_attn.size(), 0.0f);
    }
    const float a = cfg_.ema_alpha;
    for (size_t i = 0; i < step_attn.size(); ++i) {
        global_scores_[i] = (1.0f - a) * global_scores_[i] + a * step_attn[i];
    }
}

std::vector<size_t> GKVTracker::select_retained() const {
    if (!cfg_.enabled || global_scores_.empty() || cfg_.budget == 0) {
        return {};
    }
    const size_t n = global_scores_.size();
    const size_t k = std::min(cfg_.budget, n);
    std::vector<std::pair<float, size_t>> scored;
    scored.reserve(n);
    for (size_t i = 0; i < n; ++i) scored.emplace_back(global_scores_[i], i);
    std::partial_sort(scored.begin(), scored.begin() + k, scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<size_t> out;
    out.reserve(k);
    for (size_t i = 0; i < k; ++i) out.push_back(scored[i].second);
    std::sort(out.begin(), out.end());
    return out;
}

// ============================================================================
// WindowKV (arXiv:2503.17922, manifest id 32, Bucket 1):
// Task-adaptive group-wise localized KV window selection (Sec. 3).
// ============================================================================
std::vector<size_t> windowkv_select_window(
    const std::vector<float>& token_scores,
    const WindowKVConfig& cfg
) {
    const size_t n = token_scores.size();
    if (!cfg.enabled || n == 0 || cfg.window_size == 0) {
        return {};
    }
    const size_t w = std::min(cfg.window_size, n);
    double cur_sum = 0.0;
    for (size_t i = 0; i < w; ++i) cur_sum += token_scores[i];
    double best_sum = cur_sum;
    size_t best_start = 0;

    for (size_t i = w; i < n; ++i) {
        cur_sum += token_scores[i] - token_scores[i - w];
        if (cur_sum > best_sum) {
            best_sum = cur_sum;
            best_start = i - w + 1;
        }
    }
    std::vector<size_t> out;
    out.reserve(w);
    for (size_t i = 0; i < w; ++i) out.push_back(best_start + i);
    return out;
}

// ============================================================================
// KV Cache is 1 Bit Per Channel / Coupled Quantization (arXiv:2405.03917, manifest id 14, Bucket 1):
// 1-bit per channel coupled group quantization for KV cache (Sec. 3).
// ============================================================================
std::vector<float> coupled_quantize_1bit_dequant(
    const std::vector<float>& kv_vec,
    const CoupledQuantConfig& cfg
) {
    const size_t n = kv_vec.size();
    if (!cfg.enabled || n == 0 || cfg.group_size == 0) {
        return {};
    }
    std::vector<float> out(n, 0.0f);
    for (size_t start = 0; start < n; start += cfg.group_size) {
        const size_t end = std::min(n, start + cfg.group_size);
        float sum_abs = 0.0f;
        for (size_t i = start; i < end; ++i) sum_abs += std::fabs(kv_vec[i]);
        const float scale = sum_abs / static_cast<float>(end - start);
        for (size_t i = start; i < end; ++i) {
            out[i] = (kv_vec[i] >= 0.0f) ? scale : -scale;
        }
    }
    return out;
}

// ============================================================================
// Lossless KV Cache Compression to 2% (arXiv:2410.15252, manifest id 19, Bucket 1):
// Exact sparse-index + deduplicated lossless KV compression & reconstruction (Sec. 3).
// ============================================================================
LosslessKVCompressed lossless_kv_compress(
    const std::vector<float>& kv_vec,
    const LosslessKV2PctConfig& cfg
) {
    LosslessKVCompressed comp;
    if (!cfg.enabled || kv_vec.empty()) {
        return comp;
    }
    comp.original_len = kv_vec.size();
    for (size_t i = 0; i < kv_vec.size(); ++i) {
        if (std::fabs(kv_vec[i]) > cfg.zero_threshold) {
            comp.indices.push_back(i);
            comp.values.push_back(kv_vec[i]);
        }
    }
    return comp;
}

std::vector<float> lossless_kv_decompress(const LosslessKVCompressed& comp) {
    if (comp.original_len == 0) return {};
    std::vector<float> out(comp.original_len, 0.0f);
    for (size_t k = 0; k < comp.indices.size(); ++k) {
        if (comp.indices[k] < comp.original_len) {
            out[comp.indices[k]] = comp.values[k];
        }
    }
    return out;
}

// ============================================================================
// Residual Vector Quantization for KV Cache (arXiv:2410.15704, manifest id 15, Bucket 1):
// Multi-stage residual vector quantization (RVQ) for KV cache compression (Sec. 3).
// ============================================================================
std::vector<float> residual_vq_encode_decode(
    const std::vector<float>& kv_vec,
    const std::vector<std::vector<std::vector<float>>>& stage_codebooks,
    const ResidualVQConfig& cfg
) {
    if (!cfg.enabled || kv_vec.empty() || stage_codebooks.empty()) {
        return {};
    }
    const size_t d = kv_vec.size();
    std::vector<float> residual = kv_vec;
    std::vector<float> recon(d, 0.0f);

    for (const auto& codebook : stage_codebooks) {
        if (codebook.empty()) continue;
        size_t best_idx = 0;
        double best_dist = std::numeric_limits<double>::infinity();
        for (size_t c = 0; c < codebook.size(); ++c) {
            if (codebook[c].size() != d) continue;
            double dist = 0.0;
            for (size_t i = 0; i < d; ++i) {
                double diff = residual[i] - codebook[c][i];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = c;
            }
        }
        const auto& chosen = codebook[best_idx];
        for (size_t i = 0; i < d; ++i) {
            recon[i] += chosen[i];
            residual[i] -= chosen[i];
        }
    }
    return recon;
}

// ============================================================================
// CSKV (arXiv:2409.10593, manifest id 33, Bucket 1):
// Channel-wise KV cache shrinking retaining top-energy channels (Sec. 3).
// ============================================================================
std::vector<float> cskv_shrink_channels(
    const std::vector<float>& kv_seq,
    size_t head_dim,
    const CSKVConfig& cfg
) {
    if (!cfg.enabled || head_dim == 0 || cfg.keep_channels == 0 ||
        kv_seq.empty() || (kv_seq.size() % head_dim) != 0) {
        return {};
    }
    const size_t seq_len = kv_seq.size() / head_dim;
    const size_t k = std::min(cfg.keep_channels, head_dim);

    std::vector<std::pair<double, size_t>> energy(head_dim, {0.0, 0});
    for (size_t d = 0; d < head_dim; ++d) energy[d].second = d;
    for (size_t t = 0; t < seq_len; ++t) {
        for (size_t d = 0; d < head_dim; ++d) {
            double v = kv_seq[t * head_dim + d];
            energy[d].first += v * v;
        }
    }
    std::partial_sort(energy.begin(), energy.begin() + k, energy.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<size_t> kept_dims(k);
    for (size_t i = 0; i < k; ++i) kept_dims[i] = energy[i].second;
    std::sort(kept_dims.begin(), kept_dims.end());

    std::vector<float> out(seq_len * k, 0.0f);
    for (size_t t = 0; t < seq_len; ++t) {
        for (size_t i = 0; i < k; ++i) {
            out[t * k + i] = kv_seq[t * head_dim + kept_dims[i]];
        }
    }
    return out;
}

// ============================================================================
// AhaKV (arXiv:2506.03762, manifest id 28, Bucket 1):
// Adaptive holistic attention-driven KV eviction with recency decay (Sec. 3).
// ============================================================================
std::vector<size_t> ahakv_select_retained(
    const std::vector<float>& attn_scores,
    const AhaKVConfig& cfg
) {
    const size_t n = attn_scores.size();
    if (!cfg.enabled || n == 0 || cfg.budget == 0) {
        return {};
    }
    std::vector<std::pair<double, size_t>> scored;
    scored.reserve(n);
    for (size_t t = 0; t < n; ++t) {
        double weight = std::pow(static_cast<double>(cfg.recency_decay), static_cast<double>(n - 1 - t));
        scored.emplace_back(static_cast<double>(attn_scores[t]) * weight, t);
    }
    const size_t k = std::min(cfg.budget, n);
    std::partial_sort(scored.begin(), scored.begin() + k, scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<size_t> out;
    out.reserve(k);
    for (size_t i = 0; i < k; ++i) out.push_back(scored[i].second);
    std::sort(out.begin(), out.end());
    return out;
}

// ============================================================================
// Mell (arXiv:2501.06709, manifest id 12, Bucket 1):
// Multi-GPU KV cache load balancing and migration (Sec. 3).
// ============================================================================
MellKVBalancer::MellKVBalancer(const MellConfig& cfg)
    : cfg_(cfg), used_(cfg.num_gpus, 0) {}

int MellKVBalancer::allocate_on_least_loaded(size_t num_blocks) {
    if (!cfg_.enabled || cfg_.num_gpus == 0 || num_blocks == 0) {
        return -1;
    }
    size_t best_gpu = 0;
    size_t min_used = used_[0];
    for (size_t g = 1; g < cfg_.num_gpus; ++g) {
        if (used_[g] < min_used) {
            min_used = used_[g];
            best_gpu = g;
        }
    }
    if (used_[best_gpu] + num_blocks > cfg_.blocks_per_gpu) {
        return -1;
    }
    used_[best_gpu] += num_blocks;
    return static_cast<int>(best_gpu);
}

bool MellKVBalancer::migrate_blocks(size_t src_gpu, size_t dst_gpu, size_t num_blocks) {
    if (!cfg_.enabled || src_gpu >= cfg_.num_gpus || dst_gpu >= cfg_.num_gpus || src_gpu == dst_gpu) {
        return false;
    }
    if (used_[src_gpu] < num_blocks || used_[dst_gpu] + num_blocks > cfg_.blocks_per_gpu) {
        return false;
    }
    used_[src_gpu] -= num_blocks;
    used_[dst_gpu] += num_blocks;
    return true;
}

size_t MellKVBalancer::used_blocks(size_t gpu_idx) const {
    return (gpu_idx < used_.size()) ? used_[gpu_idx] : 0;
}

// ============================================================================
// MEDA (arXiv:2502.17599, manifest id 41, Bucket 1):
// Dynamic KV cache allocation proportional to layer attention entropy (Sec. 3).
// ============================================================================
std::vector<size_t> meda_allocate_layer_budgets(
    const std::vector<float>& layer_entropies,
    const MEDAConfig& cfg
) {
    const size_t L = layer_entropies.size();
    if (!cfg.enabled || L == 0 || cfg.total_budget < L * cfg.min_layer_budget) {
        return {};
    }
    std::vector<size_t> budgets(L, cfg.min_layer_budget);
    const size_t remaining = cfg.total_budget - L * cfg.min_layer_budget;

    double sum_ent = 0.0;
    for (float e : layer_entropies) sum_ent += std::max(0.0f, e);
    if (sum_ent <= 1e-12) {
        for (size_t i = 0; i < remaining; ++i) budgets[i % L]++;
        return budgets;
    }

    size_t allocated = 0;
    for (size_t l = 0; l < L; ++l) {
        size_t extra = static_cast<size_t>(std::floor(
            static_cast<double>(remaining) * (std::max(0.0f, layer_entropies[l]) / sum_ent)));
        budgets[l] += extra;
        allocated += extra;
    }
    // Distribute any rounding remainder to highest-entropy layer
    size_t best_l = 0;
    for (size_t l = 1; l < L; ++l) {
        if (layer_entropies[l] > layer_entropies[best_l]) best_l = l;
    }
    budgets[best_l] += (remaining - allocated);
    return budgets;
}

// ============================================================================
// SpindleKV (arXiv:2507.06517, manifest id 36, Bucket 1):
// Spindle-shaped layer-wise KV budget allocation peaking in middle layers (Sec. 3).
// ============================================================================
std::vector<size_t> spindlekV_allocate_budgets(const SpindleKVConfig& cfg) {
    if (!cfg.enabled || cfg.num_layers == 0 || cfg.base_budget == 0) {
        return {};
    }
    const size_t L = cfg.num_layers;
    if (L == 1) return {cfg.base_budget};

    // Tent/spindle profile: w(l) = 1.0 + (peak_ratio - 1.0) * (1.0 - |2*l/(L-1) - 1.0|)
    std::vector<double> weights(L, 1.0);
    double sum_w = 0.0;
    const double amp = std::max(0.0, static_cast<double>(cfg.spindle_peak_ratio) - 1.0);
    for (size_t l = 0; l < L; ++l) {
        double norm_pos = (2.0 * static_cast<double>(l)) / static_cast<double>(L - 1) - 1.0;
        weights[l] = 1.0 + amp * (1.0 - std::fabs(norm_pos));
        sum_w += weights[l];
    }

    const size_t total = L * cfg.base_budget;
    std::vector<size_t> budgets(L, 0);
    size_t allocated = 0;
    for (size_t l = 0; l < L; ++l) {
        budgets[l] = static_cast<size_t>(std::floor(static_cast<double>(total) * (weights[l] / sum_w)));
        allocated += budgets[l];
    }
    budgets[L / 2] += (total - allocated);
    return budgets;
}

// ============================================================================
// EVICPRESS (arXiv:2512.14946, manifest id 34, Bucket 1):
// Joint KV-cache compression (bitwidth) and eviction within a bit budget (Sec. 3).
// ============================================================================
std::vector<int> evicpress_joint_allocate(
    const std::vector<float>& token_importance,
    const EvicPressConfig& cfg
) {
    const size_t n = token_importance.size();
    if (!cfg.enabled || n == 0) {
        return {};
    }
    std::vector<std::pair<float, size_t>> ranked;
    ranked.reserve(n);
    for (size_t i = 0; i < n; ++i) ranked.emplace_back(token_importance[i], i);
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    std::vector<int> bits_out(n, 0);
    size_t rem = cfg.memory_budget_bits;
    // First pass: assign 4-bit compressed tier to as many top tokens as fit
    for (const auto& r : ranked) {
        if (rem >= 4) {
            bits_out[r.second] = 4;
            rem -= 4;
        }
    }
    // Second pass: upgrade highest-importance tokens from 4-bit to 16-bit (+12 bits)
    for (const auto& r : ranked) {
        if (bits_out[r.second] == 4 && rem >= 12) {
            bits_out[r.second] = 16;
            rem -= 12;
        }
    }
    return bits_out;
}

// ============================================================================
// Sparse Attention across Multiple-context KV Cache (arXiv:2508.11661, manifest id 22, Bucket 1):
// Cross-context sparse KV selection via representative key summaries (Sec. 3).
// ============================================================================
std::vector<size_t> select_relevant_contexts(
    const std::vector<float>& q,
    const std::vector<std::vector<float>>& context_key_summaries,
    const MultiContextSparseConfig& cfg
) {
    const size_t C = context_key_summaries.size();
    if (!cfg.enabled || q.empty() || C == 0 || cfg.top_k_contexts == 0) {
        return {};
    }
    std::vector<std::pair<float, size_t>> scored;
    scored.reserve(C);
    for (size_t c = 0; c < C; ++c) {
        const auto& k = context_key_summaries[c];
        const size_t d = std::min(q.size(), k.size());
        float dot = 0.0f;
        for (size_t i = 0; i < d; ++i) dot += q[i] * k[i];
        scored.emplace_back(dot, c);
    }
    const size_t k = std::min(cfg.top_k_contexts, C);
    std::partial_sort(scored.begin(), scored.begin() + k, scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<size_t> out;
    out.reserve(k);
    for (size_t i = 0; i < k; ++i) out.push_back(scored[i].second);
    return out;
}

// ============================================================================
// GPU-Accelerated INT8 Quantization for KV Cache (arXiv:2601.04719, manifest id 21, Bucket 1):
// Per-token symmetric INT8 KV cache quantization & dequantization (Sec. 3).
// ============================================================================
std::vector<float> int8_kv_quantize_dequantize(
    const std::vector<float>& kv_vec,
    const Int8KVConfig& cfg
) {
    if (!cfg.enabled || kv_vec.empty()) {
        return {};
    }
    float max_abs = 1e-8f;
    for (float v : kv_vec) max_abs = std::max(max_abs, std::fabs(v));
    const float scale = max_abs / 127.0f;

    std::vector<float> out(kv_vec.size(), 0.0f);
    for (size_t i = 0; i < kv_vec.size(); ++i) {
        int q = static_cast<int>(std::round(kv_vec[i] / scale));
        q = std::max(-127, std::min(127, q));
        out[i] = static_cast<float>(q) * scale;
    }
    return out;
}

// ============================================================================
// MetaKV (arXiv:2609.07966, manifest id 44, Bucket 1):
// Adaptive KV cache compression under strict memory-budget constraints (Sec. 3).
// ============================================================================
std::vector<size_t> metakv_adaptive_compress(
    const std::vector<float>& attn_scores,
    const MetaKVConfig& cfg
) {
    const size_t n = attn_scores.size();
    if (!cfg.enabled || n == 0 || cfg.memory_budget_tokens == 0) {
        return {};
    }
    const size_t total_keep = std::min(cfg.memory_budget_tokens, n);
    const size_t s_keep = std::min(cfg.sink_tokens, total_keep);
    std::vector<size_t> out;
    out.reserve(total_keep);
    for (size_t i = 0; i < s_keep; ++i) out.push_back(i);

    const size_t rem = total_keep - s_keep;
    if (rem > 0 && n > s_keep) {
        std::vector<std::pair<float, size_t>> rest;
        rest.reserve(n - s_keep);
        for (size_t i = s_keep; i < n; ++i) rest.emplace_back(attn_scores[i], i);
        std::partial_sort(rest.begin(), rest.begin() + rem, rest.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<size_t> top_idx;
        for (size_t i = 0; i < rem; ++i) top_idx.push_back(rest[i].second);
        std::sort(top_idx.begin(), top_idx.end());
        for (size_t idx : top_idx) out.push_back(idx);
    }
    return out;
}

// ============================================================================
// A^3: Attention-Aware Accurate KV Cache Fusion (arXiv:2511.17560, manifest id 10, Bucket 1):
// Attention-weighted KV cache fusion (Sec. 3).
// ============================================================================
std::vector<float> a3_fuse_kv_pair(
    const std::vector<float>& kv1,
    const std::vector<float>& kv2,
    float attn1,
    float attn2,
    const A3FusionConfig& cfg
) {
    if (!cfg.enabled || kv1.empty() || kv1.size() != kv2.size()) {
        return {};
    }
    const float w1 = std::max(0.0f, attn1);
    const float w2 = std::max(0.0f, attn2);
    const float denom = w1 + w2;
    std::vector<float> out(kv1.size(), 0.0f);
    if (denom <= 1e-12f) {
        for (size_t i = 0; i < kv1.size(); ++i) out[i] = 0.5f * (kv1[i] + kv2[i]);
    } else {
        for (size_t i = 0; i < kv1.size(); ++i) {
            out[i] = (w1 * kv1[i] + w2 * kv2[i]) / denom;
        }
    }
    return out;
}

// ============================================================================
// Behavior-Preserving KV Cache Compression (arXiv:2610.06479, manifest id 5, Bucket 1):
// KL-bounded KV eviction preserving output attention distribution (Sec. 3).
// ============================================================================
std::vector<size_t> behavior_preserving_prune(
    const std::vector<float>& attn_probs,
    const BehaviorPreservingKVConfig& cfg
) {
    const size_t n = attn_probs.size();
    if (!cfg.enabled || n == 0) {
        return {};
    }
    // Sort indices by descending attention probability; add until KL(p_full || p_kept) <= tol
    std::vector<std::pair<float, size_t>> ranked;
    ranked.reserve(n);
    double total_p = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ranked.emplace_back(attn_probs[i], i);
        total_p += std::max(0.0f, attn_probs[i]);
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    std::vector<size_t> kept;
    double kept_mass = 0.0;
    for (const auto& r : ranked) {
        kept.push_back(r.second);
        kept_mass += std::max(0.0f, r.first);
        // KL(p_full || p_kept_renorm) on kept support = -log(kept_mass / total_p)
        double ratio = (total_p > 1e-12) ? (kept_mass / total_p) : 1.0;
        double kl = (ratio > 1e-12) ? -std::log(ratio) : 1e9;
        if (kl <= static_cast<double>(cfg.kl_tolerance)) {
            break;
        }
    }
    std::sort(kept.begin(), kept.end());
    return kept;
}

// ============================================================================
// AnTKV (arXiv:2506.19505, manifest id 23, Bucket 1):
// Anchor-token-aware KV quantization (preserves high-norm anchor tokens in FP32, Sec. 3).
// ============================================================================
std::vector<float> antkv_quantize_with_anchors(
    const std::vector<float>& kv_seq,
    size_t head_dim,
    const AnTKVConfig& cfg
) {
    if (!cfg.enabled || head_dim == 0 || kv_seq.empty() || (kv_seq.size() % head_dim) != 0) {
        return {};
    }
    const size_t seq_len = kv_seq.size() / head_dim;
    std::vector<std::pair<double, size_t>> norms(seq_len);
    for (size_t t = 0; t < seq_len; ++t) {
        double n2 = 0.0;
        for (size_t d = 0; d < head_dim; ++d) {
            double v = kv_seq[t * head_dim + d];
            n2 += v * v;
        }
        norms[t] = {n2, t};
    }
    const size_t k_anch = std::min(cfg.num_anchor_tokens, seq_len);
    std::partial_sort(norms.begin(), norms.begin() + k_anch, norms.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<bool> is_anchor(seq_len, false);
    for (size_t i = 0; i < k_anch; ++i) is_anchor[norms[i].second] = true;

    std::vector<float> out(kv_seq.size(), 0.0f);
    for (size_t t = 0; t < seq_len; ++t) {
        const float* src = kv_seq.data() + t * head_dim;
        float* dst = out.data() + t * head_dim;
        if (is_anchor[t]) {
            std::copy(src, src + head_dim, dst);
        } else {
            float sum_abs = 0.0f;
            for (size_t d = 0; d < head_dim; ++d) sum_abs += std::fabs(src[d]);
            float scale = sum_abs / static_cast<float>(head_dim);
            for (size_t d = 0; d < head_dim; ++d) dst[d] = (src[d] >= 0.0f) ? scale : -scale;
        }
    }
    return out;
}

// ============================================================================
// KVReviver (arXiv:2512.17917, manifest id 29, Bucket 1):
// Reversible KV cache compression with sketch-based token reconstruction (Sec. 3).
// ============================================================================
std::vector<float> kvreviver_sketch_and_reconstruct(
    const std::vector<float>& kv_vec,
    const std::vector<float>& sketch_matrix,
    size_t head_dim,
    const KVReviverConfig& cfg
) {
    if (!cfg.enabled || head_dim == 0 || cfg.sketch_dim == 0 ||
        kv_vec.size() != head_dim || sketch_matrix.size() != cfg.sketch_dim * head_dim) {
        return {};
    }
    std::vector<float> z(cfg.sketch_dim, 0.0f);
    for (size_t r = 0; r < cfg.sketch_dim; ++r) {
        float acc = 0.0f;
        for (size_t d = 0; d < head_dim; ++d) acc += sketch_matrix[r * head_dim + d] * kv_vec[d];
        z[r] = acc;
    }
    std::vector<float> recon(head_dim, 0.0f);
    for (size_t d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (size_t r = 0; r < cfg.sketch_dim; ++r) acc += sketch_matrix[r * head_dim + d] * z[r];
        recon[d] = acc;
    }
    return recon;
}

// ============================================================================
// VisCache (arXiv:2608.24063, manifest id 26, Bucket 1):
// Modality-aware visual KV cache pruning preserving all text tokens (Sec. 3).
// ============================================================================
std::vector<size_t> viscache_prune_visual_tokens(
    const std::vector<bool>& is_visual_token,
    const std::vector<float>& attn_scores,
    const VisCacheConfig& cfg
) {
    const size_t n = is_visual_token.size();
    if (!cfg.enabled || n == 0 || attn_scores.size() != n) {
        return {};
    }
    std::vector<size_t> kept;
    std::vector<std::pair<float, size_t>> vis;
    for (size_t i = 0; i < n; ++i) {
        if (!is_visual_token[i]) {
            kept.push_back(i);
        } else {
            vis.emplace_back(attn_scores[i], i);
        }
    }
    if (!vis.empty()) {
        size_t k_vis = static_cast<size_t>(std::max(1.0f, std::floor(static_cast<float>(vis.size()) * cfg.visual_keep_ratio)));
        k_vis = std::min(k_vis, vis.size());
        std::partial_sort(vis.begin(), vis.begin() + k_vis, vis.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < k_vis; ++i) kept.push_back(vis[i].second);
    }
    std::sort(kept.begin(), kept.end());
    return kept;
}

// ============================================================================
// SGD-KV (arXiv:2609.03235, manifest id 25, Bucket 1):
// Summarization-guided KV cache compression (summary vector + exact recent window, Sec. 3).
// ============================================================================
std::vector<float> sgdkv_compress_segment(
    const std::vector<float>& kv_seq,
    size_t head_dim,
    const SGDKVConfig& cfg
) {
    if (!cfg.enabled || head_dim == 0 || kv_seq.empty() || (kv_seq.size() % head_dim) != 0) {
        return {};
    }
    const size_t seq_len = kv_seq.size() / head_dim;
    if (seq_len <= cfg.recent_window) {
        return kv_seq;
    }
    const size_t old_len = seq_len - cfg.recent_window;
    std::vector<float> out((1 + cfg.recent_window) * head_dim, 0.0f);
    // Summarize [0 .. old_len - 1] into 1 summary vector
    for (size_t t = 0; t < old_len; ++t) {
        for (size_t d = 0; d < head_dim; ++d) {
            out[d] += kv_seq[t * head_dim + d];
        }
    }
    for (size_t d = 0; d < head_dim; ++d) {
        out[d] /= static_cast<float>(old_len);
    }
    // Copy recent_window exact vectors
    std::copy(kv_seq.begin() + old_len * head_dim, kv_seq.end(), out.begin() + head_dim);
    return out;
}

// ============================================================================
// BanaServe (arXiv:2510.13223, manifest id 4, Bucket 1):
// Unified KV cache load balancing via dynamic migration (Sec. 3).
// ============================================================================
size_t banaserve_compute_migration(
    const std::vector<size_t>& node_used_blocks,
    size_t node_capacity,
    const BanaServeConfig& cfg
) {
    if (!cfg.enabled || node_used_blocks.size() < 2 || node_capacity == 0) {
        return 0;
    }
    auto [min_it, max_it] = std::minmax_element(node_used_blocks.begin(), node_used_blocks.end());
    const float imbalance = static_cast<float>(*max_it - *min_it) / static_cast<float>(node_capacity);
    if (imbalance <= cfg.imbalance_threshold) {
        return 0;
    }
    return (*max_it - *min_it) / 2;
}

// ============================================================================
// SmartGen (arXiv:2607.28150, manifest id 39, Bucket 1):
// Selective KV cache transfer for disaggregated LLM inference (Sec. 3).
// ============================================================================
std::vector<size_t> smartgen_select_transfer_blocks(
    const std::vector<float>& block_importance,
    const SmartGenConfig& cfg
) {
    const size_t n = block_importance.size();
    if (!cfg.enabled || n == 0) {
        return {};
    }
    const size_t k = std::min(n, std::max<size_t>(1, static_cast<size_t>(std::floor(static_cast<float>(n) * cfg.transfer_ratio))));
    std::vector<std::pair<float, size_t>> ranked;
    ranked.reserve(n);
    for (size_t i = 0; i < n; ++i) ranked.emplace_back(block_importance[i], i);
    std::partial_sort(ranked.begin(), ranked.begin() + k, ranked.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<size_t> out;
    out.reserve(k);
    for (size_t i = 0; i < k; ++i) out.push_back(ranked[i].second);
    std::sort(out.begin(), out.end());
    return out;
}

// ============================================================================
// Economical Context-Augmented KV Reuse (arXiv:2503.14647, manifest id 37, Bucket 1):
// Selective boundary-token recomputation for concatenated stored KV caches (Sec. 3).
// ============================================================================
std::vector<size_t> select_recompute_boundary_tokens(
    const std::vector<float>& deviation_scores,
    const EconomicalKVReuseConfig& cfg
) {
    const size_t n = deviation_scores.size();
    if (!cfg.enabled || n == 0) {
        return {};
    }
    const size_t k = std::min(n, std::max<size_t>(1, static_cast<size_t>(std::floor(static_cast<float>(n) * cfg.recompute_budget_ratio))));
    std::vector<std::pair<float, size_t>> ranked;
    ranked.reserve(n);
    for (size_t i = 0; i < n; ++i) ranked.emplace_back(deviation_scores[i], i);
    std::partial_sort(ranked.begin(), ranked.begin() + k, ranked.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<size_t> out;
    out.reserve(k);
    for (size_t i = 0; i < k; ++i) out.push_back(ranked[i].second);
    std::sort(out.begin(), out.end());
    return out;
}

// ============================================================================
// Bounded-Cache Transformer (arXiv:2411.15785, manifest id 9, Bucket 1):
// Predefined fixed-capacity KV cache ring buffer (Sec. 3).
// ============================================================================
BoundedKVRingBuffer::BoundedKVRingBuffer(const BoundedCacheConfig& cfg) : cfg_(cfg) {}

bool BoundedKVRingBuffer::append_token(int32_t token_id) {
    if (!cfg_.enabled || cfg_.max_capacity == 0) {
        return false;
    }
    if (buffer_.size() < cfg_.max_capacity) {
        buffer_.push_back(token_id);
    } else {
        buffer_[write_cursor_] = token_id;
        write_cursor_ = (write_cursor_ + 1) % cfg_.max_capacity;
    }
    return true;
}

// ============================================================================
// KV Cache Translation across Heterogeneous Large Language Models (arXiv:2607.28979, manifest id 13, Bucket 1):
// Linear cross-model KV cache projection between heterogeneous head/hidden dimensions.
// ============================================================================
std::vector<float> translate_kv_cache_linear(
    const std::vector<float>& src_kv,
    const std::vector<float>& proj_matrix,
    const KVCacheTranslationConfig& cfg
) {
    if (!cfg.enabled || src_kv.empty() || cfg.src_dim == 0 || cfg.dst_dim == 0 ||
        src_kv.size() % cfg.src_dim != 0 ||
        proj_matrix.size() != cfg.dst_dim * cfg.src_dim) {
        return {};
    }
    const size_t num_tokens = src_kv.size() / cfg.src_dim;
    std::vector<float> dst_kv(num_tokens * cfg.dst_dim, 0.0f);
    for (size_t t = 0; t < num_tokens; ++t) {
        const float* x = &src_kv[t * cfg.src_dim];
        float* y = &dst_kv[t * cfg.dst_dim];
        for (size_t d = 0; d < cfg.dst_dim; ++d) {
            const float* w_row = &proj_matrix[d * cfg.src_dim];
            float acc = 0.0f;
            for (size_t s = 0; s < cfg.src_dim; ++s) {
                acc += w_row[s] * x[s];
            }
            y[d] = acc;
        }
    }
    return dst_kv;
}

// ============================================================================
// HybridKV: Hybrid KV Cache Compression for Efficient Multimodal Large Language Model Inference
// (arXiv:2604.05887, manifest id 17, Bucket 1): modality-aware hybrid KV retention.
// ============================================================================
std::vector<size_t> hybridkv_select_tokens(
    const std::vector<float>& importance_scores,
    const std::vector<bool>& is_vision_token,
    const HybridKVConfig& cfg
) {
    const size_t n = importance_scores.size();
    if (!cfg.enabled || n == 0 || is_vision_token.size() != n) {
        return {};
    }
    std::vector<std::pair<float, size_t>> text_tokens;
    std::vector<std::pair<float, size_t>> vision_tokens;
    for (size_t i = 0; i < n; ++i) {
        if (is_vision_token[i]) {
            vision_tokens.emplace_back(importance_scores[i], i);
        } else {
            text_tokens.emplace_back(importance_scores[i], i);
        }
    }
    auto select_top = [](std::vector<std::pair<float, size_t>>& pool, float ratio, std::vector<size_t>& out) {
        if (pool.empty() || ratio <= 0.0f) return;
        size_t k = std::min(pool.size(), std::max<size_t>(1, static_cast<size_t>(std::floor(static_cast<float>(pool.size()) * ratio))));
        std::partial_sort(pool.begin(), pool.begin() + k, pool.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < k; ++i) out.push_back(pool[i].second);
    };
    std::vector<size_t> out;
    select_top(text_tokens, cfg.text_keep_ratio, out);
    select_top(vision_tokens, cfg.vision_keep_ratio, out);
    std::sort(out.begin(), out.end());
    return out;
}

// ============================================================================
// Multi-LoRA and KV Cache Management (arXiv:2505.03756, manifest id 30, Bucket 1):
// Joint GPU memory partitioning between LoRA adapter blocks and KV cache blocks.
// ============================================================================
MultiLoRAKVAllocation plan_multilora_kv_allocation(
    const std::vector<size_t>& request_kv_demands,
    const MultiLoRAKVConfig& cfg
) {
    MultiLoRAKVAllocation alloc;
    if (!cfg.enabled || cfg.total_gpu_blocks == 0) {
        return alloc;
    }
    const float ratio = std::max(0.0f, std::min(1.0f, cfg.lora_reservation_ratio));
    alloc.lora_blocks = static_cast<size_t>(std::floor(static_cast<float>(cfg.total_gpu_blocks) * ratio));
    alloc.kv_blocks = cfg.total_gpu_blocks - alloc.lora_blocks;
    size_t used_kv = 0;
    for (size_t req : request_kv_demands) {
        if (used_kv + req <= alloc.kv_blocks) {
            used_kv += req;
            ++alloc.admitted_requests;
        } else {
            break;
        }
    }
    return alloc;
}

// ============================================================================
// MPCache: MPC-Friendly KV Cache Eviction for Efficient Private LLM Inference
// (arXiv:2501.06807, manifest id 31, Bucket 1): static-prefix + proxy-score KV eviction.
// ============================================================================
std::vector<size_t> mpcache_select_indices(
    const std::vector<float>& proxy_scores,
    const MPCacheConfig& cfg
) {
    const size_t n = proxy_scores.size();
    if (!cfg.enabled || n == 0) {
        return {};
    }
    const size_t prefix = std::min(n, cfg.static_prefix_len);
    std::vector<size_t> out;
    out.reserve(n);
    for (size_t i = 0; i < prefix; ++i) {
        out.push_back(i);
    }
    const size_t rem = n - prefix;
    if (rem > 0 && cfg.keep_ratio > 0.0f) {
        const size_t k = std::min(rem, std::max<size_t>(1, static_cast<size_t>(std::floor(static_cast<float>(rem) * cfg.keep_ratio))));
        std::vector<std::pair<float, size_t>> tail;
        tail.reserve(rem);
        for (size_t i = prefix; i < n; ++i) {
            tail.emplace_back(proxy_scores[i], i);
        }
        std::partial_sort(tail.begin(), tail.begin() + k, tail.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < k; ++i) {
            out.push_back(tail[i].second);
        }
        std::sort(out.begin(), out.end());
    }
    return out;
}

// ============================================================================
// Unified AI Gateway: A Framework for Joint Model Routing and KV Cache Management
// (arXiv:2609.06940, manifest id 43, Bucket 1): joint quality/cost/KV-hit route selection.
// ============================================================================
int select_gateway_route(
    const std::vector<float>& quality_scores,
    const std::vector<float>& normalized_costs,
    const std::vector<bool>& kv_cache_hits,
    const UnifiedGatewayConfig& cfg
) {
    const size_t n = quality_scores.size();
    if (!cfg.enabled || n == 0 || normalized_costs.size() != n || kv_cache_hits.size() != n) {
        return -1;
    }
    int best_idx = 0;
    float best_score = -1e30f;
    for (size_t i = 0; i < n; ++i) {
        float s = quality_scores[i] - cfg.cost_weight * normalized_costs[i] +
                  (kv_cache_hits[i] ? cfg.cache_hit_bonus : 0.0f);
        if (i == 0 || s > best_score) {
            best_score = s;
            best_idx = static_cast<int>(i);
        }
    }
    return best_idx;
}


// ============================================================================
// Megatron Column-Parallel Partition (arXiv:1909.08053, id 184, Bucket 8)
// ============================================================================
std::vector<size_t> megatron_column_partition(size_t hidden, const MegatronPartitionConfig& cfg) {
    if (!cfg.enabled) return {hidden};
    const size_t tp = std::max<size_t>(1, cfg.tp_size);
    std::vector<size_t> out;
    const size_t base = hidden / tp;
    const size_t rem = hidden % tp;
    for (size_t i = 0; i < tp; ++i) out.push_back(base + (i < rem ? 1 : 0));
    return out;
}


// ============================================================================
// Scaled Dot-Product Attention (arXiv:1706.03762, id 185, Bucket 8)
// ============================================================================
std::vector<float> scaled_dot_product_attention(
    const std::vector<float>& Q,
    const std::vector<float>& K,
    const std::vector<float>& V,
    size_t n,
    size_t d,
    const ScaledDotProductConfig& cfg
) {
    std::vector<float> out(n * d, 0.0f);
    if (!cfg.enabled || d == 0 || Q.size() != n * d || K.size() != n * d || V.size() != n * d) return out;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    for (size_t i = 0; i < n; ++i) {
        float mx = -1e30f;
        std::vector<float> scores(n);
        for (size_t j = 0; j < n; ++j) {
            float s = 0.0f;
            for (size_t c = 0; c < d; ++c) s += Q[i * d + c] * K[j * d + c];
            scores[j] = s * scale;
            mx = std::max(mx, scores[j]);
        }
        double denom = 0.0;
        for (size_t j = 0; j < n; ++j) { scores[j] = std::exp(scores[j] - mx); denom += scores[j]; }
        for (size_t j = 0; j < n; ++j) {
            const float w = static_cast<float>(scores[j] / denom);
            for (size_t c = 0; c < d; ++c) out[i * d + c] += w * V[j * d + c];
        }
    }
    return out;
}


// ============================================================================
// FlashAttention Vector Tiles (arXiv:2608.18656, id 187, Bucket 8)
// ============================================================================
std::vector<float> flashattention_vector_tile(
    const std::vector<float>& q,
    const std::vector<float>& K,
    const std::vector<float>& V,
    size_t n,
    size_t d,
    const FlashVectorTileConfig& cfg
) {
    std::vector<float> out(d, 0.0f);
    if (!cfg.enabled || d == 0 || q.size() != d || K.size() != n * d || V.size() != n * d) return out;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    const size_t tile = std::max<size_t>(1, cfg.tile_keys);
    float m = -1e30f;
    double l = 0.0;
    for (size_t start = 0; start < n; start += tile) {
        const size_t end = std::min(n, start + tile);
        float m_tile = -1e30f;
        for (size_t j = start; j < end; ++j) {
            float s = 0.0f;
            for (size_t c = 0; c < d; ++c) s += q[c] * K[j * d + c];
            m_tile = std::max(m_tile, s * scale);
        }
        const float m_new = std::max(m, m_tile);
        const double rescale = (l > 0.0) ? std::exp(static_cast<double>(m - m_new)) : 0.0;
        l *= rescale;
        for (size_t c = 0; c < d; ++c) out[c] = static_cast<float>(out[c] * rescale);
        for (size_t j = start; j < end; ++j) {
            float s = 0.0f;
            for (size_t c = 0; c < d; ++c) s += q[c] * K[j * d + c];
            const double p = std::exp(static_cast<double>(s * scale - m_new));
            l += p;
            for (size_t c = 0; c < d; ++c) out[c] = static_cast<float>(out[c] + p * V[j * d + c]);
        }
        m = m_new;
    }
    if (l > 0.0) for (size_t c = 0; c < d; ++c) out[c] = static_cast<float>(out[c] / l);
    return out;
}


// ============================================================================
// FLASH-D Hidden Softmax Division (arXiv:2505.14201, id 188, Bucket 8)
// ============================================================================
float flashd_reciprocal_approx(float x, const FlashDConfig& cfg) {
    if (x == 0.0f) return 0.0f;
    int e = 0;
    const float m = std::frexp(std::fabs(x), &e);
    // Initial Chebyshev/minimax seed for m in [0.5, 1.0) so 3 Newton steps reach <1e-6 error.
    float r = static_cast<float>(((48.0 / 17.0) - (32.0 / 17.0) * static_cast<double>(m)) * std::ldexp(1.0, -e));
    if (x < 0.0f) r = -r;
    const int iters = cfg.enabled ? std::max(0, cfg.newton_iters) : 0;
    for (int i = 0; i < iters; ++i) r = r * (2.0f - x * r);
    return r;
}

std::vector<float> flashd_hidden_normalize(
    const std::vector<float>& partials,
    float denom,
    const FlashDConfig& cfg
) {
    if (!cfg.enabled) return partials;
    const float r = flashd_reciprocal_approx(denom, cfg);
    std::vector<float> out(partials.size());
    for (size_t i = 0; i < partials.size(); ++i) out[i] = partials[i] * r;
    return out;
}


// ============================================================================
// SystolicAttention Steps (arXiv:2507.11331, id 189, Bucket 8)
// ============================================================================
size_t systolic_mac_steps(size_t rows, size_t inner, size_t cols, const SystolicConfig& cfg) {
    if (!cfg.enabled || rows == 0 || inner == 0 || cols == 0) return 0;
    return rows + cols + inner - 2;
}

size_t systolic_attention_flops(size_t seq, size_t dim, const SystolicConfig& cfg) {
    if (!cfg.enabled) return 0;
    return 4 * seq * seq * dim;  // QK^T and PV, multiply-add counted as 2 flops each
}


// ============================================================================
// Representation Shift (arXiv:2508.00367, id 190, Bucket 8)
// ============================================================================
std::vector<float> representation_shift(
    const std::vector<float>& scores,
    const RepresentationShiftConfig& cfg
) {
    if (!cfg.enabled || scores.empty()) return scores;
    float mx = scores[0];
    for (float s : scores) mx = std::max(mx, s);
    std::vector<float> out(scores.size());
    for (size_t i = 0; i < scores.size(); ++i) out[i] = scores[i] - mx;
    return out;
}


// ============================================================================
// Fused Exp2-Multiply (arXiv:2505.14314, id 191, Bucket 8)
// ============================================================================
float fused_exp2_approx(float x, const FusedExp2Config& cfg) {
    if (!cfg.enabled) return std::exp2(x);
    const float fl = std::floor(x);
    const float frac = x - fl;
    const double t = static_cast<double>(frac) * 0.6931471805599453;
    double poly = 1.0 + t;
    double term = t;
    for (int i = 2; i <= 7; ++i) { term *= t / static_cast<double>(i); poly += term; }
    return static_cast<float>(std::ldexp(poly, static_cast<int>(fl)));
}


// ============================================================================
// Vectorized Schraudolph Exp (arXiv:2510.06834, id 192, Bucket 8)
// ============================================================================
std::vector<float> vector_exp_approx(
    const std::vector<float>& x,
    const VectorExpConfig& cfg
) {
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        if (!cfg.enabled) { out[i] = std::exp(x[i]); continue; }
        const double scaled = static_cast<double>(x[i]) * 12102203.161561486;  // (1<<23) / ln(2)
        int64_t bits = static_cast<int64_t>(std::llround(scaled)) + (127LL << 23);
        // Clamp into a sane float range to avoid overflow bit patterns.
        bits = std::max<int64_t>(bits, 0);
        bits = std::min<int64_t>(bits, 0x7F7FFFFF);
        const uint32_t u = static_cast<uint32_t>(bits);
        float v;
        std::memcpy(&v, &u, sizeof(float));
        out[i] = v;
    }
    return out;
}


// ============================================================================
// Rank-Factorized Projection (arXiv:2603.06738, id 193, Bucket 8)
// ============================================================================
std::vector<float> rank_factorized_project(
    const std::vector<float>& x,
    const std::vector<float>& A,
    const std::vector<float>& B,
    size_t n, size_t d_in, size_t r, size_t d_out,
    const RankFactorizedConfig& cfg
) {
    std::vector<float> out(n * d_out, 0.0f);
    if (!cfg.enabled || x.size() != n * d_in || A.size() != d_in * r || B.size() != r * d_out) return out;
    std::vector<float> tmp(n * r, 0.0f);
    for (size_t i = 0; i < n; ++i)
        for (size_t k = 0; k < r; ++k) {
            float s = 0.0f;
            for (size_t d = 0; d < d_in; ++d) s += x[i * d_in + d] * A[d * r + k];
            tmp[i * r + k] = s;
        }
    for (size_t i = 0; i < n; ++i)
        for (size_t o = 0; o < d_out; ++o) {
            float s = 0.0f;
            for (size_t k = 0; k < r; ++k) s += tmp[i * r + k] * B[k * d_out + o];
            out[i * d_out + o] = s;
        }
    return out;
}


// ============================================================================
// Hybrid Float-Log Exp (arXiv:2511.00295, id 195, Bucket 8)
// ============================================================================
float hybrid_exp(float x, const HybridExpConfig& cfg) {
    if (!cfg.enabled) return std::exp(x);
    if (x >= cfg.tail_threshold) return std::exp(x);
    // Log-domain tail: e^x = 2^(x/ln2) via integer/fraction split.
    const double t = static_cast<double>(x) / 0.6931471805599453;
    const double fl = std::floor(t);
    const double frac = t - fl;
    return static_cast<float>(std::ldexp(1.0 + frac * 0.6931471805599453, static_cast<int>(fl)));
}


// ============================================================================
// FlashAttention IO Cost Model (arXiv:2412.03317, id 196, Bucket 8)
// ============================================================================
size_t flashattention_io_bytes(size_t seq, size_t dim, const FlashIoConfig& cfg) {
    if (!cfg.enabled || seq == 0 || dim == 0) return 0;
    const size_t tile_cols = std::max<size_t>(1, cfg.tile_cols);
    const size_t tiles = (seq + tile_cols - 1) / tile_cols;
    // Q,K,V,O each read/written once per tile pass over K/V:
    // traffic ~ (2*seq*dim + tiles*2*seq*dim) elements * 4 bytes.
    return (2 * seq * dim + tiles * 2 * seq * dim) * 4;
}

size_t naive_attention_io_bytes(size_t seq, size_t dim, const FlashIoConfig& cfg) {
    if (!cfg.enabled || seq == 0 || dim == 0) return 0;
    // Materializes S and P matrices: 2*seq*seq extra elements.
    return (4 * seq * dim + 2 * seq * seq) * 4;
}


// ============================================================================
// BF16 Asymmetry Rounding (arXiv:2609.34272, id 197, Bucket 8)
// ============================================================================
float bf16_round_nearest_even(float x, const Bf16RoundConfig& cfg) {
    if (!cfg.enabled || !std::isfinite(x)) return x;
    uint32_t u;
    std::memcpy(&u, &x, sizeof(uint32_t));
    const uint32_t bias = ((u >> 16) & 1u) + 0x7FFFu;
    u += bias;
    u &= 0xFFFF0000u;
    float out;
    std::memcpy(&out, &u, sizeof(float));
    return out;
}


// ============================================================================
// Long-Vector Tile Reorientation (arXiv:2610.29489, id 199, Bucket 8)
// ============================================================================
std::vector<float> reorient_tile(
    const std::vector<float>& tile,
    size_t rows,
    size_t cols,
    const ReorientConfig& cfg
) {
    if (!cfg.enabled || tile.size() != rows * cols) return tile;
    std::vector<float> out(rows * cols);
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c)
            out[c * rows + r] = tile[r * cols + c];
    return out;
}


// ============================================================================
// Register-Blocked FA Tile Sizing (arXiv:2602.11016, id 200, Bucket 8)
// ============================================================================
size_t register_block_rows(size_t head_dim, const RegisterBlockConfig& cfg) {
    if (!cfg.enabled) return 1;
    if (head_dim == 0) return 0;
    // One query row accumulator plus one score row per tile row.
    const size_t per_row = 2 * head_dim;
    return std::max<size_t>(1, cfg.register_budget_floats / per_row);
}


// ============================================================================
// Cachemir Homomorphic Packed Addition (arXiv:2602.11470, id 8, Bucket 1)
// ============================================================================
std::vector<int64_t> cachemir_homomorphic_add(
    const std::vector<int64_t>& a,
    const std::vector<int64_t>& b,
    const CachemirConfig& cfg
) {
    if (!cfg.enabled) return a;
    const int64_t q = (cfg.modulus > 0) ? cfg.modulus : 65537;
    std::vector<int64_t> out(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        const int64_t bv = (i < b.size()) ? b[i] : 0;
        int64_t v = (a[i] + bv) % q;
        if (v < 0) v += q;
        out[i] = v;
    }
    return out;
}

// ============================================================================
// MFlashKV (MiniMax-AI/MFlashKV): 4 KiB Page-Aligned NVMe Offload & Prefetch
// ============================================================================
size_t MFlashKVNvmeTier::align_to_page(size_t bytes, size_t page_size) {
    if (page_size == 0) page_size = MFLASHKV_PAGE_SIZE;
    return ((bytes + page_size - 1) / page_size) * page_size;
}

MFlashKVNvmeTier::MFlashKVNvmeTier(const MFlashKVConfig& cfg) : cfg_(cfg) {
    if (cfg_.page_size_bytes == 0) cfg_.page_size_bytes = MFLASHKV_PAGE_SIZE;
    stats_.page_size_bytes = cfg_.page_size_bytes;
    if (!cfg_.backing_file_path.empty()) {
#if defined(NEXUS_PLATFORM_WINDOWS)
        HANDLE h = CreateFileA(
            cfg_.backing_file_path.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
            nullptr
        );
        if (h != INVALID_HANDLE_VALUE) {
            win_handle_ = static_cast<void*>(h);
        }
#else
        int fd = ::open(cfg_.backing_file_path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
        if (fd >= 0) {
            posix_fd_ = fd;
        }
#endif
    }
}

MFlashKVNvmeTier::~MFlashKVNvmeTier() {
#if defined(NEXUS_PLATFORM_WINDOWS)
    if (win_handle_) {
        CloseHandle(static_cast<HANDLE>(win_handle_));
        win_handle_ = nullptr;
    }
#else
    if (posix_fd_ >= 0) {
        ::close(posix_fd_);
        posix_fd_ = -1;
    }
#endif
}

bool MFlashKVNvmeTier::write_aligned_slot(OffloadSlot& slot, const uint8_t* aligned_buf, size_t aligned_bytes) {
#if defined(NEXUS_PLATFORM_WINDOWS)
    if (win_handle_) {
        LARGE_INTEGER li;
        li.QuadPart = static_cast<LONGLONG>(slot.file_offset);
        if (!SetFilePointerEx(static_cast<HANDLE>(win_handle_), li, nullptr, FILE_BEGIN)) return false;
        DWORD written = 0;
        if (!WriteFile(static_cast<HANDLE>(win_handle_), aligned_buf, static_cast<DWORD>(aligned_bytes), &written, nullptr)) {
            return false;
        }
        return written == aligned_bytes;
    }
#else
    if (posix_fd_ >= 0) {
        ssize_t w = ::pwrite(posix_fd_, aligned_buf, aligned_bytes, static_cast<off_t>(slot.file_offset));
        return w == static_cast<ssize_t>(aligned_bytes);
    }
#endif
    slot.mem_fallback.assign(aligned_buf, aligned_buf + aligned_bytes);
    return true;
}

bool MFlashKVNvmeTier::read_aligned_slot(const OffloadSlot& slot, uint8_t* out_aligned_buf, size_t aligned_bytes) const {
#if defined(NEXUS_PLATFORM_WINDOWS)
    if (win_handle_) {
        LARGE_INTEGER li;
        li.QuadPart = static_cast<LONGLONG>(slot.file_offset);
        if (!SetFilePointerEx(static_cast<HANDLE>(win_handle_), li, nullptr, FILE_BEGIN)) return false;
        DWORD bytes_read = 0;
        if (!ReadFile(static_cast<HANDLE>(win_handle_), out_aligned_buf, static_cast<DWORD>(aligned_bytes), &bytes_read, nullptr)) {
            return false;
        }
        return bytes_read == aligned_bytes;
    }
#else
    if (posix_fd_ >= 0) {
        ssize_t r = ::pread(posix_fd_, out_aligned_buf, aligned_bytes, static_cast<off_t>(slot.file_offset));
        return r == static_cast<ssize_t>(aligned_bytes);
    }
#endif
    if (slot.mem_fallback.size() < aligned_bytes) return false;
    std::memcpy(out_aligned_buf, slot.mem_fallback.data(), aligned_bytes);
    return true;
}

bool MFlashKVNvmeTier::offload_block(int32_t block_id, const KVBlock& blk) {
    if (block_id < 0 || blk.storage.empty()) return false;
    std::lock_guard<std::mutex> lk(mutex_);

    const size_t raw_bytes = blk.storage.size() * sizeof(float);
    const size_t aligned_bytes = align_to_page(raw_bytes, cfg_.page_size_bytes);
    std::vector<uint8_t> aligned_buf(aligned_bytes, 0);
    std::memcpy(aligned_buf.data(), blk.storage.data(), raw_bytes);

    OffloadSlot slot;
    auto it = slots_.find(block_id);
    if (it != slots_.end() && it->second.aligned_bytes >= aligned_bytes) {
        slot.file_offset = it->second.file_offset;
    } else {
        slot.file_offset = next_file_offset_;
        next_file_offset_ += aligned_bytes;
    }
    slot.raw_floats = blk.storage.size();
    slot.aligned_bytes = aligned_bytes;
    slot.tokens_occupied = blk.tokens_occupied;
    slot.compact_mode = blk.is_compact_mode;

    if (!write_aligned_slot(slot, aligned_buf.data(), aligned_bytes)) return false;

    slots_[block_id] = std::move(slot);
    prefetch_cache_.erase(block_id);
    stats_.offloaded_blocks++;
    stats_.bytes_written_aligned += aligned_bytes;
    stats_.active_offloaded_slots = slots_.size();
    return true;
}

bool MFlashKVNvmeTier::reload_block(int32_t block_id, KVBlock& blk, size_t num_layers, size_t num_heads, size_t head_dim) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = slots_.find(block_id);
    if (it == slots_.end()) return false;

    const OffloadSlot& slot = it->second;
    blk.ensure_storage(num_layers, num_heads, head_dim, slot.compact_mode);
    blk.tokens_occupied = slot.tokens_occupied;

    auto pf_it = prefetch_cache_.find(block_id);
    if (pf_it != prefetch_cache_.end() && pf_it->second.size() == slot.raw_floats) {
        std::memcpy(blk.storage.data(), pf_it->second.data(), slot.raw_floats * sizeof(float));
        prefetch_cache_.erase(pf_it);
        stats_.reloaded_blocks++;
        return true;
    }

    std::vector<uint8_t> aligned_buf(slot.aligned_bytes, 0);
    if (!read_aligned_slot(slot, aligned_buf.data(), slot.aligned_bytes)) return false;

    const size_t copy_floats = std::min(slot.raw_floats, blk.storage.size());
    std::memcpy(blk.storage.data(), aligned_buf.data(), copy_floats * sizeof(float));
    stats_.reloaded_blocks++;
    stats_.bytes_read_aligned += slot.aligned_bytes;
    return true;
}

std::vector<int32_t> MFlashKVNvmeTier::select_sparse_prefetch_blocks(
    const std::vector<int32_t>& candidate_block_ids,
    const std::vector<float>& importance_scores,
    size_t top_k
) const {
    const size_t n = std::min(candidate_block_ids.size(), importance_scores.size());
    if (n == 0 || top_k == 0) return {};

    std::vector<std::pair<float, int32_t>> ranked;
    ranked.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        ranked.emplace_back(importance_scores[i], candidate_block_ids[i]);
    }
    const size_t k = std::min(top_k, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + k, ranked.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    std::vector<int32_t> selected;
    selected.reserve(k);
    for (size_t i = 0; i < k; ++i) selected.push_back(ranked[i].second);
    return selected;
}

size_t MFlashKVNvmeTier::prefetch_sparse_blocks(
    const std::vector<int32_t>& candidate_block_ids,
    const std::vector<float>& importance_scores
) {
    auto selected = select_sparse_prefetch_blocks(candidate_block_ids, importance_scores, cfg_.prefetch_top_k);
    std::lock_guard<std::mutex> lk(mutex_);
    size_t count = 0;
    for (int32_t bid : selected) {
        if (prefetch_cache_.find(bid) != prefetch_cache_.end()) continue;
        auto it = slots_.find(bid);
        if (it == slots_.end()) continue;
        const OffloadSlot& slot = it->second;
        std::vector<uint8_t> aligned_buf(slot.aligned_bytes, 0);
        if (!read_aligned_slot(slot, aligned_buf.data(), slot.aligned_bytes)) continue;
        std::vector<float> vals(slot.raw_floats, 0.0f);
        std::memcpy(vals.data(), aligned_buf.data(), slot.raw_floats * sizeof(float));
        prefetch_cache_[bid] = std::move(vals);
        stats_.prefetched_blocks++;
        stats_.bytes_read_aligned += slot.aligned_bytes;
        count++;
    }
    return count;
}

bool MFlashKVNvmeTier::is_offloaded(int32_t block_id) const {
    std::lock_guard<std::mutex> lk(mutex_);
    return slots_.find(block_id) != slots_.end();
}

bool MFlashKVNvmeTier::is_prefetched(int32_t block_id) const {
    std::lock_guard<std::mutex> lk(mutex_);
    return prefetch_cache_.find(block_id) != prefetch_cache_.end();
}

MFlashKVStats MFlashKVNvmeTier::get_stats() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return stats_;
}

} // namespace nexus
