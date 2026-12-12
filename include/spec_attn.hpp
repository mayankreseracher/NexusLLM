#pragma once

#include "nexus_common.hpp"
#include "paged_cache.hpp"
#include "partition_manager.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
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

// EAGLE (arXiv:2401.15077, manifest id 71, Bucket 3):
// Feature-level autoregressive drafting with [f_t; e_{t+1}] fusion and tree expansion (Sec. 3).
struct EagleConfig {
    bool enabled = false;        // Default-off to preserve existing behavior
    size_t hidden_dim = 64;      // Model hidden dimension d
    size_t tree_depth = 3;       // Maximum draft tree depth
    size_t branch_factor = 2;    // Top-k branches per tree node
};

struct EagleTreeNode {
    int32_t token_id = 0;
    int32_t parent_idx = -1;     // -1 for root
    size_t depth = 0;
    float log_prob = 0.0f;
    std::vector<float> feature;  // Predicted hidden feature f_hat
};

class EagleDraftHead {
public:
    explicit EagleDraftHead(const EagleConfig& cfg = EagleConfig{});

    // Set fusion projection weights: fc_weights [hidden_dim x (2 * hidden_dim)], fc_bias [hidden_dim].
    void set_fusion_weights(std::vector<float> fc_weights, std::vector<float> fc_bias);

    // Sec. 3: Fuse target hidden feature f_t and token embedding e_{t+1} -> fused feature h_t.
    // Computes SiLU(W_fc * [f_t; e_{t+1}] + b_fc).
    std::vector<float> fuse_feature_and_embedding(
        const std::vector<float>& f_t,
        const std::vector<float>& e_next
    ) const;

    // Expand a draft tree of depth `cfg_.tree_depth` with `cfg_.branch_factor` per node,
    // given root feature f_0, root token embedding e_1, and callbacks for:
    //   logits_fn(feature) -> vocab logits
    //   embed_fn(token_id) -> token embedding
    std::vector<EagleTreeNode> expand_draft_tree(
        const std::vector<float>& root_feature,
        int32_t root_token_id,
        const std::function<std::vector<float>(const std::vector<float>&)>& logits_fn,
        const std::function<std::vector<float>(int32_t)>& embed_fn
    ) const;

    const EagleConfig& config() const { return cfg_; }

private:
    EagleConfig cfg_;
    std::vector<float> fc_weights_; // [d x 2d]
    std::vector<float> fc_bias_;    // [d]
};

// Fast Inference from Transformers via Speculative Decoding (arXiv:2211.17192, manifest id 72, Bucket 3):
// Exact rejection sampling + residual distribution + bonus token sampling (Alg. 1, Sec. 2.2).
struct SpeculativeSamplingConfig {
    bool enabled = false;  // Default-off
    size_t gamma = 4;      // Draft lookahead length
};

struct SpeculativeSamplingResult {
    std::vector<int32_t> accepted_tokens; // Accepted draft tokens + 1 resampled/bonus token
    size_t num_draft_accepted = 0;        // Number of draft tokens accepted before first rejection
};

class SpeculativeSampler {
public:
    explicit SpeculativeSampler(const SpeculativeSamplingConfig& cfg = SpeculativeSamplingConfig{});

    // Verify `draft_tokens` [gamma] with `draft_probs` [gamma][vocab] and `target_probs` [gamma+1][vocab].
    // Uses uniform draws `u_draws` [gamma] in [0, 1) and `sample_draw` in [0, 1) for deterministic testing.
    SpeculativeSamplingResult verify_and_sample(
        const std::vector<int32_t>& draft_tokens,
        const std::vector<std::vector<float>>& draft_probs,
        const std::vector<std::vector<float>>& target_probs,
        const std::vector<float>& u_draws,
        float sample_draw
    ) const;

    const SpeculativeSamplingConfig& config() const { return cfg_; }

private:
    SpeculativeSamplingConfig cfg_;
};

// Online Speculative Decoding (arXiv:2310.07177, manifest id 83, Bucket 3):
// Online KL-divergence distillation update of draft logits toward target distribution (Sec. 3).
struct OnlineSpeculativeConfig {
    bool enabled = false;  // Default-off
    float lr = 0.1f;       // Online distillation step size
};

class OnlineSpeculativeUpdater {
public:
    explicit OnlineSpeculativeUpdater(const OnlineSpeculativeConfig& cfg = OnlineSpeculativeConfig{});

    // Update `draft_logits` in-place via KL(p_target || q_draft) gradient step:
    //   z_draft -= lr * (softmax(z_draft) - p_target)
    // Returns post-update KL divergence.
    float update_draft_logits(
        std::vector<float>& draft_logits,
        const std::vector<float>& target_probs
    ) const;

private:
    OnlineSpeculativeConfig cfg_;
};

// Staged Speculative Decoding (arXiv:2308.04623, manifest id 87, Bucket 3):
// Two-stage hierarchical draft-verify (tiny drafter -> medium drafter -> target, Sec. 3).
struct StagedSpeculativeConfig {
    bool enabled = false;  // Default-off
};

class StagedSpeculativePipeline {
public:
    explicit StagedSpeculativePipeline(const StagedSpeculativeConfig& cfg = StagedSpeculativeConfig{});

    // Verify `stage1_tokens` against `stage2_accepted_tokens` and then `target_accepted_tokens`.
    // Returns the longest prefix accepted by both Stage 2 and Target.
    std::vector<int32_t> verify_hierarchy(
        const std::vector<int32_t>& stage1_tokens,
        const std::vector<int32_t>& stage2_tokens,
        const std::vector<int32_t>& target_tokens
    ) const;

private:
    StagedSpeculativeConfig cfg_;
};

// Faster Cascades via Speculative Decoding (arXiv:2405.19261, manifest id 84, Bucket 3):
// Speculative cascade deferral rule combining drafter confidence with target verification (Sec. 3).
struct CascadeSpeculativeConfig {
    bool enabled = false;             // Default-off
    float deferral_threshold = 0.6f;  // Accept drafter if draft_prob >= threshold
};

class CascadeSpeculativeRouter {
public:
    explicit CascadeSpeculativeRouter(const CascadeSpeculativeConfig& cfg = CascadeSpeculativeConfig{});

    // Returns true if drafter token is accepted directly (no target deferral needed).
    bool accept_without_deferral(float draft_max_prob) const;

private:
    CascadeSpeculativeConfig cfg_;
};

// RASD: Retrieval-Augmented Speculative Decoding (arXiv:2503.03434, manifest id 82, Bucket 3):
// Retrieval-augmented speculative drafting from matched context suffixes (Sec. 3).
struct RASDConfig {
    bool enabled = false;     // Default-off
    size_t match_len = 3;     // Suffix length to match in retrieved corpus
    size_t max_draft_len = 5; // Maximum draft tokens to emit
};

class RASDDrafter {
public:
    explicit RASDDrafter(const RASDConfig& cfg = RASDConfig{});

    std::vector<int32_t> draft_from_retrieval(
        const std::vector<int32_t>& context_tokens,
        const std::vector<int32_t>& retrieved_tokens
    ) const;

private:
    RASDConfig cfg_;
};

// SpecMemo (arXiv:2506.01986, manifest id 81, Bucket 3):
// Lightweight n-gram suffix-memoization speculative drafter (Sec. 3).
struct SpecMemoConfig {
    bool enabled = false;      // Default-off
    size_t ngram_order = 3;    // Prefix n-gram length
    size_t max_draft_len = 4;  // Maximum draft tokens to emit
};

class SpecMemoNgramCache {
public:
    explicit SpecMemoNgramCache(const SpecMemoConfig& cfg = SpecMemoConfig{});

    void observe_sequence(const std::vector<int32_t>& tokens);
    std::vector<int32_t> draft_next(const std::vector<int32_t>& context) const;

private:
    SpecMemoConfig cfg_;
    std::unordered_map<uint64_t, int32_t> ngram_table_;
    static uint64_t hash_ngram(const int32_t* ptr, size_t len);
};

// Decoding Speculative Decoding (arXiv:2402.01528, manifest id 79, Bucket 3):
// Analytical speedup model & optimal draft-length (gamma*) selection (Sec. 3).
struct OptimalSpecLenConfig {
    bool enabled = false;  // Default-off
    size_t max_gamma = 12; // Maximum candidate draft length
};

size_t compute_optimal_speculative_length(
    float acceptance_rate,
    float draft_to_target_cost,
    const OptimalSpecLenConfig& cfg
);

// Speculative Speculative Decoding (arXiv:2603.03251, manifest id 80, Bucket 3):
// Pre-drafted next-step branch cache overlapping draft & verification (Sec. 3).
struct SpecSpecConfig {
    bool enabled = false;  // Default-off
};

class SpecSpecPrefetcher {
public:
    explicit SpecSpecPrefetcher(const SpecSpecConfig& cfg = SpecSpecConfig{});

    void cache_predraft(int32_t predicted_accept_tok, std::vector<int32_t> next_draft);
    std::vector<int32_t> lookup_predraft(int32_t actual_accept_tok) const;

private:
    SpecSpecConfig cfg_;
    std::unordered_map<int32_t, std::vector<int32_t>> predraft_cache_;
};

// Component-Aware Self-Speculative Decoding in Hybrid Language Models (arXiv:2605.01106, manifest id 77, Bucket 3):
// Skip quadratic attention layers during draft pass while retaining SSM/MLP layers (Sec. 3).
struct HybridSelfSpecConfig {
    bool enabled = false;             // Default-off
    bool skip_attn_in_draft = true;   // Skip quadratic attention layers in draft
};

std::vector<size_t> hybrid_self_spec_draft_layers(
    const std::vector<bool>& is_attention_layer,
    const HybridSelfSpecConfig& cfg
);

// Hybrid Spark (arXiv:2611.05611, manifest id 74, Bucket 3):
// Content-adaptive drafter selection based on token entropy (Sec. 3).
struct HybridSparkConfig {
    bool enabled = false;             // Default-off
    float entropy_threshold = 1.5f;   // Threshold above which neural drafter is chosen
};

std::string hybrid_spark_select_drafter(
    float content_entropy,
    const HybridSparkConfig& cfg
);


// Self-Speculative Masked Diffusion (arXiv:2510.03929, manifest id 73, Bucket 3):
// Confidence-ordered unmasking schedule for masked-diffusion self-speculation:
// highest-confidence masked positions are revealed round by round (Sec. 3).
struct MaskedDiffusionConfig {
    bool enabled = false;              // Default-off
    size_t tokens_per_round = 2;       // Parallel unmasking width
};

std::vector<std::vector<size_t>> masked_diffusion_unmask_rounds(
    const std::vector<float>& confidences,
    const MaskedDiffusionConfig& cfg
);


// Prompt-Based Speculative Decoding for Grammatical Error Correction
// (arXiv:2612.01605, manifest id 75, Bucket 3):
// Prompt-conditioned draft source selection: when the prompt task tag is
// GEC and the correction exemplar similarity clears the threshold, draft
// from the prompt exemplar; otherwise fall back to the base drafter (Sec. 3).
struct PromptSpecGecConfig {
    bool enabled = false;              // Default-off
    float exemplar_similarity_threshold = 0.8f;
};

std::string prompt_spec_gec_select_source(
    const std::string& task_tag,
    float exemplar_similarity,
    const PromptSpecGecConfig& cfg
);


// ELIAS: Efficient LLM Inference via Adaptive Speculative Decoding
// (arXiv:2612.13901, manifest id 76, Bucket 3):
// Adaptive draft length from the measured acceptance rate, clamped to
// [min_len, max_len] and monotonic in acceptance (Sec. 3).
struct EliasConfig {
    bool enabled = false;              // Default-off
    size_t default_len = 4;            // Returned when disabled
    size_t min_len = 1;
    size_t max_len = 8;
};

size_t elias_adapt_length(float acceptance_rate, const EliasConfig& cfg);


// Speculative Decoding: Exploiting Speculative Execution (arXiv:2203.16487, manifest id 78, Bucket 3):
// Exact speculative sampling: accept the draft token with probability
// min(1, q(x)/p(x)); on rejection resample from norm(max(0, q-p)) (Sec. 2).
struct SpecSamplingConfig {
    bool enabled = false;  // Default-off
};

int speculative_accept_token(
    size_t draft_token,
    const std::vector<float>& draft_probs,
    const std::vector<float>& target_probs,
    float uniform_draw,
    const SpecSamplingConfig& cfg
);


// Secure Speculative Decoding (arXiv:2610.08678, manifest id 85, Bucket 3):
// Trust-gated acceptance: a draft token is accepted only if it ranks within
// the target trust top-k AND its target probability clears the floor, so a
// malicious drafter cannot force off-distribution tokens (Sec. 3).
struct SecureSpecConfig {
    bool enabled = false;              // Default-off
    size_t trust_topk = 2;
    float min_target_prob = 0.05f;
};

bool secure_spec_accept(
    size_t draft_token,
    const std::vector<float>& target_probs,
    const SecureSpecConfig& cfg
);


// Speculative Decoding and the Curse of Multilinguality (arXiv:2605.30580, manifest id 86, Bucket 3):
// Language-adaptive draft length: token fertility (bytes per token) differs
// by language, so the draft length is scaled by the language factor (Sec. 3).
struct MultilingualSpecConfig {
    bool enabled = false;              // Default-off
    size_t base_len = 4;
    float fertility_en = 1.0f;         // Tokens-per-line fertility factors
    float fertility_zh = 0.6f;
    float fertility_ar = 0.8f;
};

size_t multilingual_spec_length(const std::string& language, const MultilingualSpecConfig& cfg);


// Training-Free Relaxed Speculative Decoding (arXiv:2607.08690, manifest id 88, Bucket 3):
// Relaxed acceptance: accept the draft token when its target probability is
// at least beta times the target maximum (beta=1 recovers strict greedy) (Sec. 3).
struct RelaxedSpecConfig {
    bool enabled = false;              // Default-off
    float beta = 0.5f;
};

bool relaxed_spec_accept(
    const std::vector<float>& target_probs,
    size_t draft_token,
    const RelaxedSpecConfig& cfg
);


// The Disparate Impacts of Speculative Decoding (arXiv:2510.02128, manifest id 89, Bucket 3):
// Fairness audit metric: acceptance-rate disparity (max-min) across user
// groups, each given as (accepted, total) pairs (Sec. 4).
struct SpecDisparityConfig {
    bool enabled = false;  // Default-off
};

float spec_acceptance_disparity(
    const std::vector<std::pair<int, int>>& group_accepted_total,
    const SpecDisparityConfig& cfg
);


// Mistletoe: Stealthy Acceleration-Collapse Attacks on Speculative Decoding
// (arXiv:2605.14005, manifest id 90, Bucket 3):
// Collapse detector: flag when the latest acceptance rate falls below
// (running mean - k*std) of prior windows, the signature of a stealthy
// acceptance-collapse attack (Sec. 3).
struct MistletoeConfig {
    bool enabled = false;              // Default-off
    float k_sigma = 2.0f;
    size_t min_history = 3;
};

bool mistletoe_detect_collapse(
    const std::vector<float>& acceptance_history,
    const MistletoeConfig& cfg
);

} // namespace nexus
