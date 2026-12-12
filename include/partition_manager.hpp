#pragma once

#include "nexus_common.hpp"
#include "paged_cache.hpp"
#include "quantization.hpp"
#include <vector>
#include <string>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <deque>
#include <algorithm>
#include <cmath>
#include <random>

namespace nexus {

// ============================================================================
// Issue 1: Spin Sparsity Partition & Sparse Indexer
// Maps coarse-grained sparse block selection -> physical page IDs for a query
// ============================================================================
struct SparsityPartition {
    uint32_t query_token_id = 0;
    std::vector<int32_t> selected_page_ids;  // Top-K physical pages selected for this query
    float score_threshold = 0.0f;           // Adaptive threshold based on query attention distribution
    uint32_t coarse_block_id = 0;           // Coarse centroid index identifying the cluster
};

// Spin (arXiv:2604.26837) per-block history for shadow predictive indexing
struct SpinBlockHistory {
    float ema_score = 0.0f;
    float score_variance = 0.0f;
    uint32_t last_evaluated_step = 0;
    bool is_predicted_cold = false;
};

// Abstract interface for sparse KV indexing algorithms (Spin, H2O, StreamingLLM, etc.)
class ISparseIndexer {
public:
    virtual ~ISparseIndexer() = default;

    virtual SparsityPartition index_query(
        uint32_t query_token_id,
        const float* query_vec,
        size_t head_dim,
        const std::vector<int32_t>& block_table,
        PagedKVCacheManager& kv_mgr,
        size_t layer_idx,
        size_t kv_head_idx,
        float retention_ratio,
        size_t recent_window_blocks
    ) = 0;
};

// Spin (arXiv:2604.26837) Centroid-Based Sparse Indexer implementation
class SpinCentroidIndexer : public ISparseIndexer {
public:
    std::unordered_map<int32_t, SpinBlockHistory> block_history_;
    static constexpr float EMA_ALPHA = 0.85f;
    static constexpr float COLD_THRESHOLD = 0.015f;
    static constexpr float VARIANCE_EXPLORATION_THRESHOLD = 0.05f;
    static constexpr float EXPLORATION_PROBABILITY = 0.1f;
    uint64_t current_query_step_ = 0;
    // Per-request seeded RNG so benchmarking is reproducible:
    std::mt19937 rng_{1337};
    uint32_t rng_cache_ = 0;
    int rng_bits_left_ = 0;

    uint64_t total_candidates_ = 0;
    uint64_t skipped_count_ = 0;

    std::vector<float> layer_skip_ratios_;

    SpinCentroidIndexer() {
        block_history_.reserve(16384);
        block_history_.max_load_factor(0.5f);
    }

    void init_layer_skip_ratios(size_t num_layers) {
        layer_skip_ratios_.clear();
        if (num_layers == 0) return;
        layer_skip_ratios_.resize(num_layers);
        if (num_layers == 1) {
            layer_skip_ratios_[0] = 0.70f;
            return;
        }
        for (size_t i = 0; i < num_layers; ++i) {
            float frac = static_cast<float>(i) / static_cast<float>(num_layers - 1);
            // Early layers (semantic): 0.85 retention -> deep layers: 0.55 retention
            layer_skip_ratios_[i] = 0.85f - frac * (0.85f - 0.55f);
        }
    }

    void init_layer_skip_ratios(size_t num_layers, float early_ratio, float deep_ratio) {
        layer_skip_ratios_.clear();
        if (num_layers == 0) return;
        layer_skip_ratios_.resize(num_layers);
        if (num_layers == 1) {
            layer_skip_ratios_[0] = early_ratio;
            return;
        }
        for (size_t i = 0; i < num_layers; ++i) {
            float frac = static_cast<float>(i) / static_cast<float>(num_layers - 1);
            layer_skip_ratios_[i] = early_ratio - frac * (early_ratio - deep_ratio);
        }
    }

    void seed_exploration(uint64_t request_seed) {
        rng_.seed(static_cast<std::mt19937::result_type>(request_seed));
        rng_bits_left_ = 0;
    }

    inline float exploration_roll() {
        if (rng_bits_left_ < 16) {
            rng_cache_ = rng_();
            rng_bits_left_ = 32;
        }
        uint16_t val = static_cast<uint16_t>(rng_cache_ & 0xFFFF);
        rng_cache_ >>= 16;
        rng_bits_left_ -= 16;
        return static_cast<float>(val) * (1.0f / 65536.0f);
    }

    double get_skip_rate() const {
        return total_candidates_ == 0 ? 0.0 : static_cast<double>(skipped_count_) / static_cast<double>(total_candidates_);
    }

    size_t get_history_size() const {
        return block_history_.size();
    }

    void reset_history() {
        block_history_.clear();
        current_query_step_ = 0;
        total_candidates_ = 0;
        skipped_count_ = 0;
    }

    inline float compute_centroid_dot(const float* query_vec, const float* c_vec, size_t head_dim) const {
        float dot = 0.0f;
        size_t d = 0;
#if defined(NEXUS_HAVE_AVX2)
        __m256 vdot = _mm256_setzero_ps();
        for (; d + 8 <= head_dim; d += 8) {
            vdot = _mm256_fmadd_ps(_mm256_loadu_ps(query_vec + d), _mm256_loadu_ps(c_vec + d), vdot);
        }
        alignas(32) float arr[8];
        _mm256_store_ps(arr, vdot);
        dot = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
#endif
        for (; d < head_dim; ++d) {
            dot += query_vec[d] * c_vec[d];
        }
        float norm_factor = 1.0f / std::sqrt(static_cast<float>(head_dim));
        return dot * norm_factor;
    }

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
    ) override {
        SparsityPartition sp;
        sp.query_token_id = query_token_id;
        if (block_table.empty() || head_dim == 0) return sp;

        float retention = !layer_skip_ratios_.empty()
            ? layer_skip_ratios_[std::min(layer_idx, layer_skip_ratios_.size() - 1)]
            : retention_ratio;

        size_t total_blocks = block_table.size();
        size_t num_recent = std::min(recent_window_blocks, total_blocks);
        size_t historical_blocks = total_blocks - num_recent;
        size_t top_k = std::max<size_t>(1, static_cast<size_t>(historical_blocks * retention));

        size_t c_stride = kv_mgr.get_num_heads() * head_dim;
        std::vector<std::pair<float, int32_t>> scores;
        scores.reserve(historical_blocks);

        for (size_t b = 0; b < historical_blocks; ++b) {
            int32_t blk_id = block_table[b];
            total_candidates_++;
            SpinBlockHistory& hist = block_history_[blk_id];

            // 2. SKIP DECISION
            if (hist.is_predicted_cold &&
                hist.score_variance < VARIANCE_EXPLORATION_THRESHOLD &&
                exploration_roll() > EXPLORATION_PROBABILITY) {
                float score = hist.ema_score; // shadow prediction, no compute
                skipped_count_++;
                scores.push_back({score, blk_id});
                continue;
            }

            // 3. Otherwise score page against query vector
            KVBlock* blk = kv_mgr.get_block(blk_id);
            float actual = 0.0f;
            if (blk && blk->k_centroid && blk->centroid_valid) {
                const float* c_vec = blk->k_centroid + (layer_idx * c_stride) + (kv_head_idx * head_dim);
                actual = compute_centroid_dot(query_vec, c_vec, head_dim);
            }

            // 4. UPDATE HISTORY using Welford-style running updates
            if (hist.last_evaluated_step == 0 && hist.ema_score == 0.0f) {
                hist.ema_score = actual;
                hist.score_variance = 0.0f;
            } else {
                float delta = actual - hist.ema_score;
                hist.ema_score += (1.0f - EMA_ALPHA) * delta;
                // Running variance of |delta|, NOT naive squared diffs:
                hist.score_variance = EMA_ALPHA * hist.score_variance
                                    + (1.0f - EMA_ALPHA) * (std::fabs(delta) - hist.score_variance);
            }
            hist.is_predicted_cold = (hist.ema_score < COLD_THRESHOLD);
            hist.last_evaluated_step = static_cast<uint32_t>(current_query_step_);
            scores.push_back({actual, blk_id});
        }

        // 5. Increment current query step
        ++current_query_step_;

        // 6. BOUNDED GROWTH: every 1000 steps, sweep block_history_ and erase
        // entries where last_evaluated_step + 1000 < current_query_step_
        if (current_query_step_ % 1000 == 0) {
            size_t before_sz = block_history_.size();
            for (auto it = block_history_.begin(); it != block_history_.end(); ) {
                if (it->second.last_evaluated_step + 1000 < current_query_step_) {
                    it = block_history_.erase(it);
                } else {
                    ++it;
                }
            }
            size_t after_sz = block_history_.size();
            std::cout << "[Spin Indexer] Sweep at step " << current_query_step_
                      << ": map size " << before_sz << " -> " << after_sz << "\n";
        }

        // 7. Sort/select top-K by emitted score; populate SparsityPartition
        if (top_k < scores.size()) {
            std::partial_sort(scores.begin(), scores.begin() + top_k, scores.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            sp.score_threshold = scores[top_k - 1].first;
        } else if (!scores.empty()) {
            sp.score_threshold = scores.back().first;
        }

        sp.selected_page_ids.reserve(top_k + num_recent);
        size_t take_hist = std::min(top_k, scores.size());
        for (size_t i = 0; i < take_hist; ++i) {
            sp.selected_page_ids.push_back(scores[i].second);
        }
        for (size_t i = historical_blocks; i < total_blocks; ++i) {
            sp.selected_page_ids.push_back(block_table[i]);
        }

        if (!sp.selected_page_ids.empty()) {
            sp.coarse_block_id = static_cast<uint32_t>(sp.selected_page_ids[0]);
        }
        return sp;
    }
};

// ============================================================================
// TriAttention (Paper #7, arXiv:2604.04921) Page Scorer
// S(i) = ||k_i|| * (center_cosine_i + sum_m alpha_m * cos(freq_m * dist))
// Cache cos() values for the BLOCK_SIZE distinct distances per page; do not recompute per token.
// Harmonic frequency step: 0.01f per harmonic.
// ============================================================================
inline float compute_triattention_page_score(
    const TriAttentionPageMetadata& meta,
    size_t block_start_pos,
    size_t current_query_pos,
    const float* head_trig_coeffs,
    size_t num_coeffs)
{
    float page_score = 0.0f;
    // Cache cos() values for the BLOCK_SIZE distinct distances per page
    float trig_cache[BLOCK_SIZE];

    for (size_t i = 0; i < BLOCK_SIZE; ++i) {
        size_t token_pos = block_start_pos + i;
        size_t dist = (current_query_pos >= token_pos) ? (current_query_pos - token_pos) : 0;
        float dist_f = static_cast<float>(dist);

        float sum_trig = 0.0f;
        if (head_trig_coeffs && num_coeffs > 0) {
            for (size_t m = 0; m < num_coeffs; ++m) {
                // Harmonic frequency step 0.01f per harmonic
                float freq_m = static_cast<float>(m + 1) * 0.01f;
                sum_trig += head_trig_coeffs[m] * std::cos(freq_m * dist_f);
            }
        }
        trig_cache[i] = sum_trig;
    }

    for (size_t i = 0; i < BLOCK_SIZE; ++i) {
        float norm = meta.token_norms[i];
        if (norm <= 0.0f) continue; // Unoccupied slot

        float center_cos = QuantizationKernel::fp16_to_fp32(meta.center_cosines[i]);
        float token_score = norm * (center_cos + trig_cache[i]);
        page_score += token_score;
    }

    return page_score;
}

// Eviction policy selector for BucketedLRUCache
enum class EvictionPolicy {
    LRU = 0,
    TRIATTENTION = 1,
    // H2O Heavy-Hitter Oracle (manifest paper id 3, arXiv:2306.14048):
    // retain pages with the highest cumulative attention score; evict lowest first.
    // Opt-in only — default policy remains LRU, so behavior is unchanged until enabled.
    HEAVY_HITTER = 2
};

// ============================================================================
// Issue 2: Spin 64-Bucket Recency Ring LRU
// True temporal decay with O(1) access updates, pinning support, and O(64) bounded victim scan
// (LRU/TriAttention policies; HEAVY_HITTER scans all tracked blocks for the global minimum)
// Extended with TriAttention (arXiv:2604.04921) Intrinsic Score Eviction Hook
// ============================================================================
class BucketedLRUCache {
public:
    static constexpr uint32_t NUM_BUCKETS = 64;

    BucketedLRUCache() = default;

    void set_eviction_policy(EvictionPolicy policy) {
        std::lock_guard<std::mutex> lock(mutex_);
        eviction_policy_ = policy;
    }

    EvictionPolicy get_eviction_policy() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return eviction_policy_;
    }

    void set_decay_constant(float decay) {
        std::lock_guard<std::mutex> lock(mutex_);
        score_decay_constant_ = decay;
    }

    float get_decay_constant() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return score_decay_constant_;
    }

    void update_intrinsic_score(int32_t block_id, float score) {
        std::lock_guard<std::mutex> lock(mutex_);
        intrinsic_scores_[block_id] = {score, current_tick_};
    }

    // H2O (arXiv:2306.14048) heavy-hitter tracking: accumulate attention score
    // per block over the generation. Unlike intrinsic scores these never decay;
    // a page attended to heavily at any point stays a heavy hitter.
    // Recording while heavy-hitter eviction is disabled is harmless (scores are
    // simply unused until EvictionPolicy::HEAVY_HITTER is selected).
    void record_attention_score(int32_t block_id, float attention_score) {
        if (!std::isfinite(attention_score) || attention_score <= 0.0f) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        heavy_hitter_scores_[block_id] += static_cast<double>(attention_score);
    }

    double heavy_hitter_score(int32_t block_id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = heavy_hitter_scores_.find(block_id);
        return (it == heavy_hitter_scores_.end()) ? 0.0 : it->second;
    }

    void set_heavy_hitter_enabled(bool enable) {
        std::lock_guard<std::mutex> lock(mutex_);
        eviction_policy_ = enable ? EvictionPolicy::HEAVY_HITTER : EvictionPolicy::LRU;
    }

    bool is_heavy_hitter_enabled() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return eviction_policy_ == EvictionPolicy::HEAVY_HITTER;
    }

    float intrinsic_score(int32_t block_id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = intrinsic_scores_.find(block_id);
        if (it == intrinsic_scores_.end()) {
            return -1.0f;
        }
        uint32_t ticks_since = (current_tick_ >= it->second.last_update_tick)
            ? (current_tick_ - it->second.last_update_tick) : 0;
        return it->second.score * std::exp(-score_decay_constant_ * static_cast<float>(ticks_since));
    }

    void record_access(int32_t block_id, uint32_t ref_count = 1) {
        std::lock_guard<std::mutex> lock(mutex_);
        current_tick_++;
        // If block has multiple references (shared system prompt prefix), boost into warm/hot sector
        uint32_t target_bucket = (ref_count > 1)
            ? ((current_tick_ + NUM_BUCKETS / 2) % NUM_BUCKETS)
            : (current_tick_ % NUM_BUCKETS);

        // Remove from previous bucket if already tracked (O(1) amortized via bucket index map)
        auto it = block_bucket_.find(block_id);
        if (it != block_bucket_.end()) {
            uint32_t old_bucket = it->second;
            auto& old_list = buckets_[old_bucket];
            for (auto dit = old_list.begin(); dit != old_list.end(); ++dit) {
                if (*dit == block_id) {
                    old_list.erase(dit);
                    break;
                }
            }
        }

        buckets_[target_bucket].push_back(block_id);
        block_bucket_[block_id] = target_bucket;
    }

    void mark_evictable(int32_t block_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = block_bucket_.find(block_id);
        if (it != block_bucket_.end()) {
            uint32_t old_bucket = it->second;
            auto& old_list = buckets_[old_bucket];
            for (auto dit = old_list.begin(); dit != old_list.end(); ++dit) {
                if (*dit == block_id) {
                    old_list.erase(dit);
                    break;
                }
            }
        }
        // Place in oldest bucket for priority eviction (unpinning if was pinned)
        pinned_.erase(block_id);
        uint32_t oldest_bucket = (current_tick_ + 1) % NUM_BUCKETS;
        buckets_[oldest_bucket].push_front(block_id);
        block_bucket_[block_id] = oldest_bucket;
    }

    // Fully delete block from bucket and map to prevent double-free
    void remove(int32_t block_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        pinned_.erase(block_id);
        intrinsic_scores_.erase(block_id);
        heavy_hitter_scores_.erase(block_id);
        auto it = block_bucket_.find(block_id);
        if (it != block_bucket_.end()) {
            uint32_t old_bucket = it->second;
            auto& old_list = buckets_[old_bucket];
            for (auto dit = old_list.begin(); dit != old_list.end(); ++dit) {
                if (*dit == block_id) {
                    old_list.erase(dit);
                    break;
                }
            }
            block_bucket_.erase(it);
        }
    }

    // Pinning support for mandatory pages
    void pin(int32_t block_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        pinned_.insert(block_id);
    }

    void unpin(int32_t block_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        pinned_.erase(block_id);
    }

    bool is_pinned(int32_t block_id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return pinned_.find(block_id) != pinned_.end();
    }

    // Victim selection: scans NUM_BUCKETS (64 slots) from oldest to newest tick, skipping pinned blocks
    // If eviction_policy_ == EvictionPolicy::TRIATTENTION:
    // Among same-recency bucket candidates, prefer LOWEST intrinsic score.
    // Intrinsic scores decay with recency: effective = score * exp(-decay * ticks_since_update).
    // Blocks with NO intrinsic score yet use bucket's default ordering.
    // If eviction_policy_ == EvictionPolicy::HEAVY_HITTER (H2O, arXiv:2306.14048):
    // Scans across all recency buckets to evict the unpinned page with the LOWEST
    // cumulative attention score globally (breaking equal-score ties by oldest bucket),
    // retaining high-attention heavy hitters even if older than cold transient pages.
    int32_t evict_next() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (eviction_policy_ == EvictionPolicy::HEAVY_HITTER) {
            uint32_t best_bucket = 0;
            auto best_it = buckets_[0].end();
            bool found = false;
            double lowest_cumulative = std::numeric_limits<double>::infinity();

            for (uint32_t i = 0; i < NUM_BUCKETS; ++i) {
                uint32_t idx = (current_tick_ + 1 + i) % NUM_BUCKETS;
                auto& b_list = buckets_[idx];
                if (b_list.empty()) continue;

                for (auto it = b_list.begin(); it != b_list.end(); ++it) {
                    int32_t blk = *it;
                    if (pinned_.count(blk)) continue;

                    auto s_it = heavy_hitter_scores_.find(blk);
                    double cumulative = (s_it == heavy_hitter_scores_.end()) ? 0.0 : s_it->second;
                    if (!found || cumulative < lowest_cumulative) {
                        lowest_cumulative = cumulative;
                        best_bucket = idx;
                        best_it = it;
                        found = true;
                    }
                }
            }

            if (found) {
                int32_t victim = *best_it;
                buckets_[best_bucket].erase(best_it);
                block_bucket_.erase(victim);
                intrinsic_scores_.erase(victim);
                heavy_hitter_scores_.erase(victim);
                return victim;
            }
            return -1;
        }

        for (uint32_t i = 0; i < NUM_BUCKETS; ++i) {
            uint32_t idx = (current_tick_ + 1 + i) % NUM_BUCKETS;
            auto& b_list = buckets_[idx];
            if (b_list.empty()) continue;

            if (eviction_policy_ == EvictionPolicy::LRU) {
                // Default pure LRU ordering (identical to pre-Phase-4)
                while (!b_list.empty()) {
                    int32_t victim = b_list.front();
                    b_list.pop_front();
                    if (pinned_.count(victim)) {
                        b_list.push_back(victim);
                        break;
                    }
                    block_bucket_.erase(victim);
                    intrinsic_scores_.erase(victim);
                    heavy_hitter_scores_.erase(victim);
                    return victim;
                }
            } else {
                // TriAttention Eviction Hook:
                // Among same-recency bucket candidates, prefer LOWEST intrinsic score.
                auto best_it = b_list.end();
                float lowest_effective = std::numeric_limits<float>::infinity();
                bool found_unscored = false;

                for (auto it = b_list.begin(); it != b_list.end(); ++it) {
                    int32_t blk = *it;
                    if (pinned_.count(blk)) continue;

                    auto s_it = intrinsic_scores_.find(blk);
                    if (s_it == intrinsic_scores_.end()) {
                        // Unscored candidate: takes bucket's default ordering if no scored candidate is lower
                        if (!found_unscored && best_it == b_list.end()) {
                            best_it = it;
                            found_unscored = true;
                        }
                    } else {
                        uint32_t ticks_since = (current_tick_ >= s_it->second.last_update_tick)
                            ? (current_tick_ - s_it->second.last_update_tick) : 0;
                        float eff = s_it->second.score * std::exp(-score_decay_constant_ * static_cast<float>(ticks_since));
                        if (eff < lowest_effective) {
                            lowest_effective = eff;
                            best_it = it;
                            found_unscored = false;
                        }
                    }
                }

                if (best_it != b_list.end()) {
                    int32_t victim = *best_it;
                    b_list.erase(best_it);
                    block_bucket_.erase(victim);
                    intrinsic_scores_.erase(victim);
                    heavy_hitter_scores_.erase(victim);
                    return victim;
                }
            }
        }
        return -1; // No unpinned blocks evictable
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return block_bucket_.size();
    }

    bool empty() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return block_bucket_.empty();
    }

private:
    struct IntrinsicScoreRecord {
        float score = 0.0f;
        uint32_t last_update_tick = 0;
    };

    uint32_t current_tick_ = 0;
    std::array<std::deque<int32_t>, NUM_BUCKETS> buckets_;
    std::unordered_map<int32_t, uint32_t> block_bucket_;
    std::unordered_set<int32_t> pinned_;
    std::unordered_map<int32_t, IntrinsicScoreRecord> intrinsic_scores_;
    // H2O cumulative attention score per block (never decayed; see HEAVY_HITTER policy)
    std::unordered_map<int32_t, double> heavy_hitter_scores_;
    float score_decay_constant_ = 0.01f;
    EvictionPolicy eviction_policy_ = EvictionPolicy::LRU;
    mutable std::mutex mutex_;
};

// ============================================================================
// Issue 3: P2 Two-Level Paged Metadata Architecture (Design Specification)
// Scales to 10M+ KV blocks without flat std::vector<int32_t> blowup.
// Documented for multi-node / enterprise context scaling.
// ============================================================================
struct MetadataSegment {
    int32_t entries[256];       // 256 physical block indices per segment
    uint8_t flags[256];         // Residency flags, dirty state, reference bits
};

struct MetadataPageTable {
    MetadataSegment* segment_dir[256] = {nullptr};  // Level 0 directory (256 segments)
    // Level 1: segments allocated on demand (256 * 256 = 65,536 page entries per table)
    ~MetadataPageTable() {
        for (size_t i = 0; i < 256; ++i) {
            delete segment_dir[i];
            segment_dir[i] = nullptr;
        }
    }
};

// ============================================================================
// Issue 4: Mandatory vs Buffering Budget Split
// Protects recent sliding window & prefix blocks from being evicted under memory pressure
// ============================================================================
struct RequestBudget {
    uint32_t mandatory_pages = 0;   // Never evicted (e.g. recent context window, system prompt)
    uint32_t buffering_pages = 0;   // Dynamically resizable by PD scheduler under HBM pressure

    uint32_t total() const { return mandatory_pages + buffering_pages; }
};

// Memory Partition Scope for Tenancy & PD Isolation
enum class PartitionScope : uint32_t {
    PREFILL_DEDICATED = 0,
    DECODE_DEDICATED = 1,
    SHARED_TENANT = 2,
    ISOLATED_TENANT = 3
};

// Head-Wise Page View: Decouples physical page offsets down to individual attention heads
struct HeadWisePage {
    int32_t physical_block_id = -1;
    size_t head_index = 0;
    size_t layer_index = 0;
    size_t tokens_occupied = 0;
    float* key_head_ptr = nullptr;
    float* val_head_ptr = nullptr;
    float* centroid_head_ptr = nullptr;
};

// Memory Partition: Manages a budgeted slice of physical KV blocks with LRU decay
class MemoryPartition {
public:
    MemoryPartition(const std::string& partition_id, PartitionScope scope, size_t block_budget, std::shared_ptr<PagedKVCacheManager> kv_mgr)
        : partition_id_(partition_id), scope_(scope), kv_mgr_(kv_mgr) {
        budget_.buffering_pages = static_cast<uint32_t>(block_budget);
        budget_.mandatory_pages = 0;
    }

    MemoryPartition(const std::string& partition_id, PartitionScope scope, RequestBudget budget, std::shared_ptr<PagedKVCacheManager> kv_mgr)
        : partition_id_(partition_id), scope_(scope), budget_(budget), kv_mgr_(kv_mgr) {}

    const std::string& get_partition_id() const { return partition_id_; }
    PartitionScope get_scope() const { return scope_; }
    size_t get_budget() const { return budget_.total(); }
    RequestBudget get_request_budget() const { std::lock_guard<std::mutex> lock(mutex_); return budget_; }
    size_t get_allocated_count() const { std::lock_guard<std::mutex> lock(mutex_); return allocated_blocks_.size(); }

    // Dynamic buffering budget resize (called by PD scheduler under global memory pressure)
    void resize_buffering(uint32_t new_buffering_count) {
        std::vector<int32_t> to_evict;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (new_buffering_count < budget_.buffering_pages) {
                uint32_t diff = budget_.buffering_pages - new_buffering_count;
                budget_.buffering_pages = new_buffering_count;
                for (uint32_t i = 0; i < diff; ++i) {
                    int32_t victim = lru_.evict_next();
                    if (victim >= 0) {
                        allocated_blocks_.erase(victim);
                        auto it = std::find(allocation_order_.begin(), allocation_order_.end(), victim);
                        if (it != allocation_order_.end()) allocation_order_.erase(it);
                        to_evict.push_back(victim);
                    }
                }
            } else {
                budget_.buffering_pages = new_buffering_count;
            }
        }
        if (!to_evict.empty() && kv_mgr_) {
            kv_mgr_->release_blocks(to_evict);
        }
    }

    void set_mandatory_budget(uint32_t mandatory_count) {
        std::lock_guard<std::mutex> lock(mutex_);
        budget_.mandatory_pages = mandatory_count;
        update_pins_locked();
    }

    // Allocate physical blocks with eviction performed outside the partition mutex to avoid serialization
    std::vector<int32_t> allocate_blocks(size_t count) {
        std::vector<int32_t> to_evict;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            uint32_t total_budget = budget_.total();
            if (allocated_blocks_.size() + count > total_budget) {
                size_t needed = (allocated_blocks_.size() + count) - total_budget;
                for (size_t i = 0; i < needed; ++i) {
                    int32_t victim = lru_.evict_next();
                    if (victim >= 0) {
                        allocated_blocks_.erase(victim);
                        auto it = std::find(allocation_order_.begin(), allocation_order_.end(), victim);
                        if (it != allocation_order_.end()) allocation_order_.erase(it);
                        to_evict.push_back(victim);
                    }
                }
            }
        }

        // Evict outside lock
        if (!to_evict.empty() && kv_mgr_) {
            kv_mgr_->release_blocks(to_evict);
        }

        if (!kv_mgr_) return {};
        auto blocks = kv_mgr_->allocate_blocks(count);

        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (int32_t b : blocks) {
                allocated_blocks_.insert(b);
                allocation_order_.push_back(b);
                lru_.record_access(b, 1);
            }
            // Incremental pinning: newly allocated blocks are the most recent;
            // pin them if mandatory_pages > 0 and unpin oldest mandatory if window shifted
            if (budget_.mandatory_pages > 0) {
                for (int32_t b : blocks) {
                    lru_.pin(b);
                }
                // If allocation order now exceeds mandatory_pages, unpin anything pushed out of mandatory zone
                if (allocation_order_.size() > budget_.mandatory_pages) {
                    size_t unpin_count = allocation_order_.size() - budget_.mandatory_pages;
                    for (size_t i = 0; i < unpin_count; ++i) {
                        lru_.unpin(allocation_order_[i]);
                    }
                }
            }
        }
        return blocks;
    }

    // O(1) release using std::unordered_set membership, full LRU removal, and O(N+M) allocation_order_ pruning
    void release_blocks(const std::vector<int32_t>& block_ids) {
        std::vector<int32_t> to_release;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            std::unordered_set<int32_t> release_set(block_ids.begin(), block_ids.end());
            for (int32_t b : block_ids) {
                if (allocated_blocks_.erase(b)) {
                    lru_.remove(b); // Fully remove from LRU ring
                    lru_.unpin(b);  // Unpin immediately
                    to_release.push_back(b);
                }
            }
            // Hash-set lookup: O(N + M) instead of O(N * M)
            for (auto it = allocation_order_.begin(); it != allocation_order_.end(); ) {
                if (release_set.count(*it)) {
                    it = allocation_order_.erase(it);
                } else {
                    ++it;
                }
            }
            // Re-pin the most recent mandatory_pages after removal
            size_t to_pin = std::min<size_t>(budget_.mandatory_pages, allocation_order_.size());
            for (size_t i = 0; i < to_pin; ++i) {
                size_t idx = allocation_order_.size() - 1 - i;
                lru_.pin(allocation_order_[idx]);
            }
        }

        // Release in underlying manager outside partition lock
        if (!to_release.empty() && kv_mgr_) {
            kv_mgr_->release_blocks(to_release);
        }
    }

    // Resolves head-wise page descriptors with verified KVBlock layout offsets
    HeadWisePage get_head_page(int32_t block_id, size_t layer_idx, size_t head_idx) {
        HeadWisePage hp;
        hp.physical_block_id = block_id;
        hp.layer_index = layer_idx;
        hp.head_index = head_idx;
        if (!kv_mgr_) return hp;

        KVBlock* blk = kv_mgr_->get_block(block_id);
        if (!blk || !blk->key_data || !blk->value_data) return hp;

        size_t n_heads = kv_mgr_->get_num_heads();
        size_t h_dim = kv_mgr_->get_head_dim();
        size_t stride = n_heads * BLOCK_SIZE * h_dim;

        hp.tokens_occupied = blk->tokens_occupied;
        hp.key_head_ptr = blk->key_data + (layer_idx * stride) + (head_idx * BLOCK_SIZE * h_dim);
        hp.val_head_ptr = blk->value_data + (layer_idx * stride) + (head_idx * BLOCK_SIZE * h_dim);
        if (blk->k_centroid) {
            hp.centroid_head_ptr = blk->k_centroid + (layer_idx * n_heads * h_dim) + (head_idx * h_dim);
        }
        return hp;
    }

    // Thread-safe access to LRU statistics
    size_t get_lru_size() const { return lru_.size(); }

    void record_block_access(int32_t block_id, uint32_t ref_count = 1) {
        lru_.record_access(block_id, ref_count);
    }

    // H2O heavy-hitter retention passthroughs (default-off; see BucketedLRUCache)
    void enable_heavy_hitter_retention(bool enable) {
        lru_.set_heavy_hitter_enabled(enable);
    }

    bool is_heavy_hitter_retention_enabled() const {
        return lru_.is_heavy_hitter_enabled();
    }

    void record_block_attention(int32_t block_id, float attention_score) {
        lru_.record_attention_score(block_id, attention_score);
    }

    double heavy_hitter_score(int32_t block_id) const {
        return lru_.heavy_hitter_score(block_id);
    }

    bool is_block_pinned(int32_t block_id) const {
        return lru_.is_pinned(block_id);
    }

private:
    void update_pins_locked() {
        // Unpin all first
        for (int32_t b : allocated_blocks_) {
            lru_.unpin(b);
        }
        // Pin the most recent mandatory_pages from allocation order
        size_t to_pin = std::min<size_t>(budget_.mandatory_pages, allocation_order_.size());
        for (size_t i = 0; i < to_pin; ++i) {
            size_t idx = allocation_order_.size() - 1 - i;
            lru_.pin(allocation_order_[idx]);
        }
    }

    std::string partition_id_;
    PartitionScope scope_;
    RequestBudget budget_;
    std::shared_ptr<PagedKVCacheManager> kv_mgr_;
    std::unordered_set<int32_t> allocated_blocks_;
    std::vector<int32_t> allocation_order_;
    BucketedLRUCache lru_;
    mutable std::mutex mutex_;
};

// Global Partition Manager
class PartitionManager {
public:
    static PartitionManager& instance() {
        static PartitionManager mgr;
        return mgr;
    }

    std::shared_ptr<MemoryPartition> create_partition(
        const std::string& id, 
        PartitionScope scope, 
        size_t budget, 
        std::shared_ptr<PagedKVCacheManager> kv_mgr
    ) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto part = std::make_shared<MemoryPartition>(id, scope, budget, kv_mgr);
        partitions_[id] = part;
        return part;
    }

    std::shared_ptr<MemoryPartition> create_partition_with_budget(
        const std::string& id, 
        PartitionScope scope, 
        RequestBudget budget, 
        std::shared_ptr<PagedKVCacheManager> kv_mgr
    ) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto part = std::make_shared<MemoryPartition>(id, scope, budget, kv_mgr);
        partitions_[id] = part;
        return part;
    }

    std::shared_ptr<MemoryPartition> get_partition(const std::string& id) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = partitions_.find(id);
        if (it != partitions_.end()) return it->second;
        return nullptr;
    }

    void remove_partition(const std::string& id) {
        std::lock_guard<std::mutex> lock(mutex_);
        partitions_.erase(id);
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        partitions_.clear();
    }

private:
    PartitionManager() = default;
    mutable std::mutex mutex_;
    std::unordered_map<std::string, std::shared_ptr<MemoryPartition>> partitions_;
};

} // namespace nexus
