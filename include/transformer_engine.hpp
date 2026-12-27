#pragma once

#include "nexus_common.hpp"
#include "memory_tier.hpp"
#include "paged_cache.hpp"
#include "disaggregated_pipeline.hpp"
#include "transformer_ops.hpp"
#include "model_loader.hpp"
#include "unique_attn.hpp"
#include "fast_mtp.hpp"
#include "moe_router.hpp"
#include "ssm_gdn.hpp"
#include "spec_attn.hpp"
#include "louver.hpp"
#include "quantization.hpp"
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

public:
    // Unified Research Optimization Suite (55+ Literature Mechanisms Wired into Runtime)
    struct ResearchSuiteTelemetry {
        size_t active_papers_count = 0;
        size_t selected_kv_tokens = 0;
        size_t selected_experts = 0;
        size_t recommended_spec_len = 0;
        size_t fa_io_bytes = 0;
        float compressed_energy_ratio = 1.0f;
    };

    void configure_research_suite(bool enable_all_optimizations);
    size_t get_active_research_paper_count() const { return research_active_count_; }
    ResearchSuiteTelemetry run_research_pipeline_step(
        size_t layer_idx,
        size_t seq_len,
        const std::vector<float>& attn_scores,
        const std::vector<float>& router_logits,
        std::vector<float>& kv_buffer
    );

private:
    bool research_suite_enabled_ = false;
    size_t research_active_count_ = 0;
    PyramidKVConfig pyramid_kv_cfg_;
    MiniCacheConfig minicache_cfg_;
    LayerCondensedKVConfig lckv_cfg_;
    FastGenConfig fastgen_cfg_;
    KVSharerConfig kvsharer_cfg_;
    PyramidInferConfig pyramidinfer_cfg_;
    CacheGenConfig cachegen_cfg_;
    EigenAttentionConfig eigen_attn_cfg_;
    LayerKVConfig layer_kv_cfg_;
    InfiniGenConfig infinigen_cfg_;
    KVCARConfig kvcar_cfg_;
    KVLinkConfig kvlink_cfg_;
    GKVConfig gkv_cfg_;
    WindowKVConfig window_kv_cfg_;
    CoupledQuantConfig coupled_quant_cfg_;
    LosslessKV2PctConfig lossless_kv_cfg_;
    ResidualVQConfig residual_vq_cfg_;
    CSKVConfig cskv_cfg_;
    AhaKVConfig ahakv_cfg_;
    MellConfig mell_cfg_;
    MEDAConfig meda_cfg_;
    SpindleKVConfig spindlekv_cfg_;
    EvicPressConfig evicpress_cfg_;
    MultiContextSparseConfig multi_ctx_sparse_cfg_;
    VAttentionConfig vattn_cfg_;
    FlashIoConfig flash_io_cfg_;
    RegisterBlockConfig reg_block_cfg_;
    Bf16RoundConfig bf16_round_cfg_;
    ReorientConfig reorient_cfg_;
    FlashDConfig flashd_cfg_;
    SystolicConfig systolic_cfg_;
    HybridExpConfig hybrid_exp_cfg_;
    MFlashKVConfig mflashkv_cfg_;
    GptqConfig gptq_cfg_;
    QuaRotConfig quarot_cfg_;
    SpinQuantConfig spinquant_cfg_;
    KurTailConfig kurtail_cfg_;
    ButterflyQuantConfig butterfly_cfg_;
    BiasCompQuantConfig bias_comp_cfg_;
    CoreQConfig coreq_cfg_;
    MosaicQuantConfig mosaic_cfg_;
    SpectrumQuantConfig spectrum_quant_cfg_;
    BtcLlmConfig btc_llm_cfg_;
    WINDQuantConfig wind_quant_cfg_;
    FP4Config fp4_cfg_;
    WushConfig wush_cfg_;
    GreedyHadamardConfig hadamard_cfg_;
    BabaiGPTQConfig babai_cfg_;
    SbvrConfig sbvr_cfg_;
    EagleConfig eagle_cfg_;
    OnlineSpeculativeConfig online_spec_cfg_;
    StagedSpeculativeConfig staged_spec_cfg_;
    CascadeSpeculativeConfig cascade_spec_cfg_;
    OptimalSpecLenConfig optimal_spec_cfg_;
    HybridSelfSpecConfig hybrid_self_spec_cfg_;
    EliasConfig elias_spec_cfg_;
    RelaxedSpecConfig relaxed_spec_cfg_;
    SpecMemoConfig spec_memo_cfg_;
    // 4. FlashAttention Variants (5 papers)
    TransformerOps::FlashAttention2Config fa2_cfg_;
    TransformerOps::FlashAttention3Config fa3_cfg_;
    TransformerOps::IntFlashAttentionConfig int_fa_cfg_;
    TransformerOps::FlashMaskConfig flash_mask_cfg_;
    TransformerOps::LampAttentionConfig lamp_attn_cfg_;
    // 5. MoE Routing & Expert Management (19 papers)
    DeepSeekMoEConfig deepseek_moe_cfg_;
    SwitchConfig switch_moe_cfg_;
    MoEExpertRouter::ExpertSkippingConfig expert_skip_cfg_;
    MoEExpertRouter::ExpertFlowConfig expert_flow_cfg_;
    AsrDownsampleConfig asr_downsample_cfg_;
    VisionMoeBalanceConfig vision_moe_cfg_;
    GemConfig gem_moe_cfg_;
    TaskSignatureConfig task_sig_cfg_;
    BayesianMoeConfig bayesian_moe_cfg_;
    CanonicalTopkConfig canonical_topk_cfg_;
    LemoeConfig lemoe_cfg_;
    EvomoeConfig evomoe_cfg_;
    EnterpriseExpertConfig enterprise_exp_cfg_;
    WdmoePlaceConfig wdmoe_place_cfg_;
    WdmoeRouteConfig wdmoe_route_cfg_;
    FactorLlmConfig factor_llm_cfg_;
    SciDfmConfig sci_dfm_cfg_;
    MoeloraConfig moelora_cfg_;
    NetmoeConfig netmoe_cfg_;
    // 6. SSM / Mamba / Linear Attention (15 papers)
    MambaS6Config mamba_s6_cfg_;
    MambaMimConfig mamba_mim_cfg_;
    ForgettingBoundConfig forgetting_cfg_;
    PointCloudMixConfig pointcloud_mix_cfg_;
    MambaCspConfig mamba_csp_cfg_;
    AudioMambaConfig audio_mamba_cfg_;
    BimambaPlusConfig bimamba_plus_cfg_;
    MimIstdConfig mim_istd_cfg_;
    VisionMambaConfig vision_mamba_cfg_;
    DifferentialMambaConfig diff_mamba_cfg_;
    SfMambaConfig sf_mamba_cfg_;
    FscilConfig fscil_cfg_;
    MambaSeaConfig mamba_sea_cfg_;
    UshapeMambaConfig ushape_mamba_cfg_;
    DeepMineConfig deepmine_cfg_;
    // 7. Remaining KV-Cache, Math, Quantization, Speculative, Louver & Spin (47 papers)
    Int8KVConfig int8_kv_cfg_;
    MetaKVConfig meta_kv_cfg_;
    A3FusionConfig a3_fusion_cfg_;
    BehaviorPreservingKVConfig behavior_kv_cfg_;
    AnTKVConfig ant_kv_cfg_;
    KVReviverConfig kv_reviver_cfg_;
    VisCacheConfig viscache_cfg_;
    SGDKVConfig sgdkv_cfg_;
    BanaServeConfig banaserve_cfg_;
    SmartGenConfig smartgen_cfg_;
    EconomicalKVReuseConfig econ_kv_cfg_;
    BoundedCacheConfig bounded_cache_cfg_;
    KVCacheTranslationConfig kv_trans_cfg_;
    HybridKVConfig hybrid_kv_cfg_;
    MultiLoRAKVConfig multilora_kv_cfg_;
    MPCacheConfig mpcache_cfg_;
    UnifiedGatewayConfig unified_gw_cfg_;
    MegatronPartitionConfig megatron_part_cfg_;
    ScaledDotProductConfig scaled_dp_cfg_;
    FlashVectorTileConfig flash_vtile_cfg_;
    RepresentationShiftConfig rep_shift_cfg_;
    FusedExp2Config fused_exp2_cfg_;
    VectorExpConfig vector_exp_cfg_;
    RankFactorizedConfig rank_fact_cfg_;
    CachemirConfig cachemir_cfg_;
    RealQConfig realq_cfg_;
    QuantCharConfig quant_char_cfg_;
    ExploitOutlierConfig exploit_outlier_cfg_;
    ProgressiveResidualConfig prog_res_cfg_;
    ActivationDenoiseConfig act_denoise_cfg_;
    GeometryPreservingConfig geom_pres_cfg_;
    SpectralRotationConfig spec_rot_cfg_;
    QuantTradeoffConfig quant_tradeoff_cfg_;
    SpeculativeSamplingConfig spec_samp2_cfg_;
    RASDConfig rasd_cfg_;
    SpecSpecConfig spec_spec_cfg_;
    HybridSparkConfig hybrid_spark_cfg_;
    MaskedDiffusionConfig masked_diff_cfg_;
    PromptSpecGecConfig prompt_gec_cfg_;
    SpecSamplingConfig spec_samp_cfg_;
    SecureSpecConfig secure_spec_cfg_;
    MultilingualSpecConfig multi_spec_cfg_;
    SpecDisparityConfig spec_disp_cfg_;
    MistletoeConfig mistletoe_cfg_;
    LouverConfig louver_cfg_;
    SpecAttnConfig spec_attn_cfg_;
    SpinConfig spin_cfg_;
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
