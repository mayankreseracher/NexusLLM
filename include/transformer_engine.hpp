#pragma once

#include "nexus_common.hpp"
#include "memory_tier.hpp"
#include "paged_cache.hpp"
#include "disaggregated_pipeline.hpp"
#include "transformer_ops.hpp"
#include "model_loader.hpp"
#include "unique_attn.hpp"
#include "fast_mtp.hpp"
#include <vector>
#include <string>
#include <memory>

namespace nexus {

struct TransformerLayerWeights {
    const float* attn_norm = nullptr;
    const float* wq = nullptr;
    const float* wk = nullptr;
    const float* wv = nullptr;
    const float* wo = nullptr;
    const float* ffn_norm = nullptr;
    const float* w_gate = nullptr;
    const float* w_up = nullptr;
    const float* w_down = nullptr;
};

// Speculative Decoding Verification Output (Medusa / EAGLE-2 / MTP)
struct SpeculativeVerifyResult {
    std::vector<int32_t> accepted_tokens; // Draft tokens confirmed by target model
    int32_t bonus_or_correction_token = 0; // Final bonus token (if all accepted) or target correction token
    size_t num_accepted = 0;               // Count of accepted draft tokens
    bool all_drafts_accepted = false;      // True if all proposed drafts matched target logits
    size_t tree_path_index = 0;            // ESP-MTP: Which branch of EspCandidateTree was accepted
    bool used_tree_draft = false;          // True if tree verification was used
};

// TriAttention (Paper #7, arXiv:2604.04921) Per-(layer, head) Centroid Accumulator
struct PreRopeCentroidAccumulator {
    // Welford running mean over pre-RoPE key vectors, fp32
    std::vector<float> mean;      // head_dim
    uint64_t count = 0;
};

class TransformerEngine {
public:
    TransformerEngine(std::shared_ptr<MemoryTierManager> tier_mgr,
                      std::shared_ptr<PagedKVCacheManager> kv_mgr,
                      const ModelMetadata& metadata);

    // Initialize real model weights into MemoryTierManager if not loaded from file
    void initialize_default_weights();

    // Full Transformer Forward Pass for a single token at position
    // Computes: Embedding -> [RMSNorm -> QKV -> RoPE -> FlashAttention -> Wo -> RMSNorm -> SwiGLU]xLayers -> FinalRMSNorm -> Logits -> Sample
    int32_t forward_token(
        int32_t current_token,
        size_t position,
        const std::vector<int32_t>& block_table,
        float temperature = 0.0f
    );

    // Prefill full sequence of prompt tokens and return next generated token
    int32_t forward_prefill(
        const std::vector<int32_t>& prompt_tokens,
        const std::vector<int32_t>& block_table,
        float temperature = 0.0f
    );

    // Forward evaluate arbitrary token sequence and return logits of final token
    std::vector<float> forward_sequence_logits(
        const std::vector<int32_t>& tokens,
        const std::vector<int32_t>& block_table
    );

    // Multi-Token Prediction (MTP) / Medusa Draft Proposal (arXiv:2401.10774 / arXiv:2402.12567)
    // Predicts top-1 candidate draft tokens for subsequent K positions
    std::vector<int32_t> predict_mtp_draft(
        int32_t current_token,
        size_t current_pos,
        size_t num_draft_tokens
    );

    // Speculative Decoding Verification Loop (EAGLE-2 / Medusa / MTP)
    // Verifies proposed draft tokens against target model forward pass.
    // Automatically accepts matching tokens, emits correction on rejection,
    // and rolls back KV cache state in O(1) time.
    SpeculativeVerifyResult forward_speculative_verify(
        int32_t current_token,
        size_t position,
        const std::vector<int32_t>& draft_tokens,
        const std::vector<int32_t>& block_table,
        float temperature = 0.0f
    );

    const ModelMetadata& get_metadata() const { return metadata_; }

    size_t get_vocab_size() const { return vocab_size_; }
    size_t get_hidden_size() const { return hidden_size_; }
    const std::vector<float>& get_default_embed_table() const { return default_embed_table_; }
    std::vector<float>& get_default_embed_table() { return default_embed_table_; }

    friend class EspMtpMaskTest;
    friend class EspMtpTreeTest;
    friend class EspMtpVerifyTest;

    // ESP-MTP Context Handoff (engine stays stateless, request owns tree state)
    void set_esp_context(InferenceRequest* req) {
        esp_context_ = req;
    }
    InferenceRequest* get_esp_context() const {
        return esp_context_;
    }

    // Single-target forward pass tracking and tree mask configuration
    size_t get_target_forward_count() const { return target_forward_count_; }
    void reset_target_forward_count() { target_forward_count_ = 0; }
    void set_tree_mask_enabled(bool enabled) { tree_mask_enabled_ = enabled; }
    bool is_tree_mask_enabled() const { return tree_mask_enabled_; }

    // Builds an [S x S] tree attention mask where mask[i * S + j] == 1 if j == i or j is an ancestor of i
    static std::vector<uint8_t> build_tree_attention_mask(
        size_t seq_len,
        const std::vector<size_t>& parent_indices
    );

    // Evaluates tree acceptance over candidate tree given per-position target logits
    SpeculativeVerifyResult evaluate_tree_acceptance(
        const EspCandidateTree& tree,
        const std::vector<std::vector<float>>& target_logits_per_pos,
        float temperature = 0.0f
    ) const;

    // Accessors for testing and introspection
    const std::vector<float>& get_act_x() const { return act_x_; }
    std::vector<float>& get_act_x() { return act_x_; }
    const std::vector<float>& get_act_logits() const { return act_logits_; }
    std::vector<float>& get_act_logits() { return act_logits_; }

    // Extracts highest-log-prob top-1 chain from EspCandidateTree
    static std::vector<int32_t> extract_top1_path(const EspCandidateTree& tree);

    std::vector<float> test_compute_mask_token(
        const std::vector<float>& logits,
        size_t top_k,
        float temperature) const {
        return compute_mask_token(logits, top_k, temperature);
    }

    void set_compute_backend(std::shared_ptr<class INexusComputeBackend> backend) {
        backend_ = backend;
    }
    std::shared_ptr<class INexusComputeBackend> get_compute_backend() const {
        return backend_;
    }

    // TriAttention (Paper #7, arXiv:2604.04921)
    void freeze_triattention_centroids() { triattention_centroid_frozen_ = true; }
    void unfreeze_triattention_centroids() { triattention_centroid_frozen_ = false; }
    bool is_triattention_centroid_frozen() const { return triattention_centroid_frozen_; }

    void set_triattention_centroid_ema(float alpha) { triattention_centroid_ema_alpha_ = alpha; }
    float get_triattention_centroid_ema() const { return triattention_centroid_ema_alpha_; }

    void enable_triattention_capture(bool enable) { triattention_capture_enabled_ = enable; }
    bool is_triattention_capture_enabled() const { return triattention_capture_enabled_; }

    // ScoutAttention (Paper #6, arXiv:2603.27138) CPU/GPU compute overlap
    void set_scout_attention_enabled(bool enabled, size_t top_k_blocks = 0) {
        scout_attention_enabled_ = enabled;
        scout_top_k_blocks_ = top_k_blocks;
    }
    bool is_scout_attention_enabled() const { return scout_attention_enabled_; }
    size_t get_scout_top_k_blocks() const { return scout_top_k_blocks_; }

    // UNIQUE (Paper #8, arXiv:2605.27740) training-free top-k sparse attention
    void set_unique_sparse_enabled(bool enabled, size_t top_k_blocks = 8, float std_offset_alpha = 1.0f) {
        unique_sparse_enabled_ = enabled;
        UniqueConfig cfg = unique_indexer_.config();
        cfg.top_k_blocks = top_k_blocks;
        cfg.std_offset_alpha = std_offset_alpha;
        unique_indexer_.set_config(cfg);
    }
    bool is_unique_sparse_enabled() const { return unique_sparse_enabled_; }
    UniqueSparseIndexer& get_unique_indexer() { return unique_indexer_; }
    const UniqueSparseIndexer& get_unique_indexer() const { return unique_indexer_; }

    // FastMTP (Paper #9, arXiv:2509.18362) position-shared MTP weights
    void set_fast_mtp_enabled(bool enabled, const FastMtpConfig& cfg = FastMtpConfig{}) {
        fast_mtp_config_ = cfg;
        fast_mtp_config_.enabled = enabled;
    }
    bool is_fast_mtp_enabled() const { return fast_mtp_config_.enabled; }
    const FastMtpConfig& get_fast_mtp_config() const { return fast_mtp_config_; }
    FastMtpDraftResult predict_fast_mtp_draft(
        int32_t current_token,
        size_t current_pos,
        size_t num_draft_tokens
    );

    void set_prefill_phase(bool is_prefill) { is_prefill_phase_ = is_prefill; }
    bool is_prefill_phase() const { return is_prefill_phase_; }

    void init_pre_rope_centroids(size_t num_layers, size_t num_kv_heads, size_t head_dim);

    const PreRopeCentroidAccumulator& get_pre_rope_centroid(size_t layer, size_t kv_head) const {
        return pre_rope_centroids_.at(layer * num_kv_heads_ + kv_head);
    }
    PreRopeCentroidAccumulator& get_pre_rope_centroid(size_t layer, size_t kv_head) {
        return pre_rope_centroids_.at(layer * num_kv_heads_ + kv_head);
    }
    const std::vector<PreRopeCentroidAccumulator>& get_all_pre_rope_centroids() const {
        return pre_rope_centroids_;
    }
    void capture_triattention_metadata(size_t layer, size_t position, const std::vector<int32_t>& block_table);

    // TurboQuant (Paper #3, arXiv:2504.19874)
    void enable_turboquant(bool enable, bool keep_fp32_k = false) {
        turboquant_enabled_ = enable;
        turboquant_keep_fp32_k_ = keep_fp32_k;
        if (kv_mgr_) {
            kv_mgr_->enable_turboquant(enable, keep_fp32_k);
        }
        if (enable && turboquant_config_.signs.empty()) {
            turboquant_config_.init(num_layers_, num_kv_heads_, head_dim_);
        }
    }
    bool is_turboquant_enabled() const { return turboquant_enabled_; }
    bool is_turboquant_keep_fp32_k() const { return turboquant_keep_fp32_k_; }
    bool is_compact_mode() const { return turboquant_enabled_ && !turboquant_keep_fp32_k_; }
    TurboQuantConfig& get_turboquant_config() { return turboquant_config_; }
    const TurboQuantConfig& get_turboquant_config() const { return turboquant_config_; }

private:
    // ESP-MTP (arXiv:2603.17942) Mask-token synthesis helper
    // Pure function of (logits, default_embed_table_, temperature)
    std::vector<float> compute_mask_token(
        const std::vector<float>& logits,
        size_t top_k,
        float temperature
    ) const;

    // Transient request pointer for ESP-MTP tree drafting (set and cleared per decode step)
    InferenceRequest* esp_context_ = nullptr;

    // Runs a single draft layer forward evaluation (act_x_ -> RMSNorm -> QKV -> RoPE -> Attn -> FFN -> act_logits_)
    void run_draft_layer(size_t current_pos, size_t depth);

    std::shared_ptr<MemoryTierManager> tier_mgr_;
    std::shared_ptr<PagedKVCacheManager> kv_mgr_;
    std::shared_ptr<class INexusComputeBackend> backend_;
    ModelMetadata metadata_;

    size_t hidden_size_ = 256;
    size_t intermediate_size_ = 512;
    size_t num_layers_ = 4;
    size_t num_heads_ = 4;
    size_t num_kv_heads_ = 4;
    size_t head_dim_ = 64;
    size_t vocab_size_ = 32000;

    // Buffer allocations for forward pass activations
    std::vector<float> act_x_;
    std::vector<float> act_norm_;
    std::vector<float> act_q_;
    std::vector<float> act_k_;
    std::vector<float> act_v_;
    std::vector<float> act_attn_out_;
    std::vector<float> act_attn_proj_;
    std::vector<float> act_gate_;
    std::vector<float> act_up_;
    std::vector<float> act_swiglu_;
    std::vector<float> act_down_;
    std::vector<float> act_logits_;

    // Default weight storage if not loaded from disk
    std::vector<float> default_embed_table_;
    std::vector<float> default_lm_head_;
    std::vector<float> default_out_norm_;
    std::vector<std::vector<float>> default_layer_data_;
    bool weights_ready_ = false;

    // Instrumentation & configuration
    size_t target_forward_count_ = 0;
    bool tree_mask_enabled_ = true;

    // TriAttention Pre-RoPE Centroid Accumulator and Configuration (arXiv:2604.04921)
    std::vector<PreRopeCentroidAccumulator> pre_rope_centroids_;
    bool triattention_centroid_frozen_ = true; // DECODE: frozen by default
    float triattention_centroid_ema_alpha_ = -1.0f; // < 0 means frozen; >= 0 switches decode to EMA
    bool is_prefill_phase_ = false;
    bool triattention_capture_enabled_ = true;

    // TurboQuant Configuration & State (Paper #3, arXiv:2504.19874)
    bool turboquant_enabled_ = false;
    bool turboquant_keep_fp32_k_ = false;
    TurboQuantConfig turboquant_config_;

    // ScoutAttention Configuration (Paper #6, arXiv:2603.27138)
    bool scout_attention_enabled_ = false;
    size_t scout_top_k_blocks_ = 0;

    // UNIQUE Top-k Sparse Attention (Paper #8, arXiv:2605.27740)
    bool unique_sparse_enabled_ = false;
    UniqueSparseIndexer unique_indexer_;

    // FastMTP (Paper #9, arXiv:2509.18362) position-shared MTP state & scratch
    FastMtpConfig fast_mtp_config_;
    std::vector<float> fast_mtp_h_curr_;
    std::vector<float> fast_mtp_h_next_;
    std::vector<float> fast_mtp_emb_;
    std::vector<float> fast_mtp_norm_e_;
    std::vector<float> fast_mtp_norm_h_;
    std::vector<float> fast_mtp_concat_;

    // Batched target forward pass for tree verification
    SpeculativeVerifyResult forward_batched_tree_verify(
        int32_t current_token,
        size_t position,
        const std::vector<int32_t>& block_table,
        float temperature
    );
};

// RAII scope guard ensuring esp_context_ is safely bound and unconditionally cleared
struct EspContextGuard {
    TransformerEngine* e;
    explicit EspContextGuard(TransformerEngine* eng, InferenceRequest* r) : e(eng) {
        if (e) e->set_esp_context(r);
    }
    ~EspContextGuard() {
        if (e) e->set_esp_context(nullptr);
    }
    // Non-copyable, non-movable
    EspContextGuard(const EspContextGuard&) = delete;
    EspContextGuard& operator=(const EspContextGuard&) = delete;
    EspContextGuard(EspContextGuard&&) = delete;
    EspContextGuard& operator=(EspContextGuard&&) = delete;
};

} // namespace nexus
