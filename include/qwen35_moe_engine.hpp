#pragma once

#include "model_loader.hpp"
#include "memory_tier.hpp"
#include "nexus_common.hpp"
#include "quantization.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace nexus {

struct Qwen35MoeConfig {
    uint32_t vocab_size = 248320;
    uint32_t num_layers = 40;
    uint32_t hidden_dim = 2048;
    uint32_t num_experts = 90;
    uint32_t top_k = 8;
    uint32_t moe_intermediate = 512;
    uint32_t shared_intermediate = 512;
    uint32_t full_attention_interval = 4;
    uint32_t attn_heads = 16;
    uint32_t attn_kv_heads = 2;
    uint32_t attn_head_dim = 256;
    uint32_t rope_dim = 64;
    float rope_freq_base = 10000000.0f;
    float rms_eps = 1e-6f;
    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_inner_size = 4096;
    uint32_t ssm_state_size = 128;
    uint32_t ssm_k_heads = 16;
    uint32_t ssm_v_heads = 32;
};

struct Qwen35MoeStats {
    bool valid = false;
    bool cuda_active = false;
    std::string backend_name = "CPU-AVX2";
    uint32_t num_layers = 0;
    uint32_t gpu_moe_layers = 0;
    uint32_t cpu_overflow_moe_layers = 0;
    uint32_t streamed_nonexp_layers = 0;
    uint32_t hot_expert_cache_slots = 0;
    size_t model_total_bytes = 0;
    size_t vram_weights_bytes = 0;
    size_t vram_state_bytes = 0;
    size_t vram_total_bytes = 0;
    size_t vram_free_after_load_bytes = 0;
    double vram_reduction_pct = 0.0;
    double load_time_ms = 0.0;
    double last_ttft_ms = 0.0;
    double last_mean_tpot_ms = 0.0;
    double last_decode_tps = 0.0;
    // Dynamic Self-Optimizing Engine telemetry
    uint64_t predictive_prefetches = 0;
    uint64_t predictive_hits = 0;
    uint32_t elastic_expansions = 0;
    uint32_t pinned_dma_active = 0;
    uint32_t dual_stream_overlap_active = 0;
};

// Forward-only hybrid CUDA-PTX / AVX2 inference engine for MoE GGUF models.
// Zero-copy mmap host backing, persistent CUDA Driver API PTX kernels
// (no cudart/nvcc required at runtime), persistent O(1) recurrent states & GQA KV
// cache in VRAM, and selective host-overflow MoE execution (only active top-K experts touched!).
class Qwen35MoeEngine {
public:
    Qwen35MoeEngine(
        std::shared_ptr<MemoryTierManager> tier_mgr,
        const ModelMetadata& metadata,
        size_t max_ctx = 2048,
        size_t vram_reserve_mb = 448,
        bool force_cpu = false,
        size_t vram_budget_mb = 0
    );
    ~Qwen35MoeEngine();

    Qwen35MoeEngine(const Qwen35MoeEngine&) = delete;
    Qwen35MoeEngine& operator=(const Qwen35MoeEngine&) = delete;

    static bool is_qwen35_moe_model(MemoryTierManager& tier_mgr, const ModelMetadata& metadata);

    bool is_valid() const { return valid_; }
    const std::string& last_error() const { return error_msg_; }
    const Qwen35MoeConfig& config() const { return cfg_; }
    size_t get_vocab_size() const { return cfg_.vocab_size; }
    size_t get_max_ctx() const { return max_ctx_; }
    const std::vector<float>& get_last_logits() const { return last_logits_; }
    Qwen35MoeStats get_stats() const;

    // Resets all Gated DeltaNet recurrent states, Conv1D history buffers, and GQA KV cache
    void reset_state();

    // Runs a single token forward pass. When need_logits=false (prefill tokens 0..T-2),
    // skips the 515 MiB output.weight LM head projection for major TTFT speedup.
    int32_t forward_token(
        int32_t token_id,
        size_t pos,
        float temperature = 0.0f,
        bool need_logits = true,
        bool download_logits = false
    );

    int32_t forward_prefill(
        const std::vector<int32_t>& prompt_tokens,
        float temperature = 0.0f,
        bool reset_first = true
    );

    int32_t generate_tokens(
        const std::vector<int32_t>& prompt_tokens,
        size_t max_new_tokens,
        float temperature,
        int32_t eos_token_id,
        std::vector<int32_t>& out_tokens,
        double* out_ttft_ms = nullptr,
        double* out_mean_tpot_ms = nullptr,
        double* out_prefill_tps = nullptr,
        double* out_decode_tps = nullptr,
        double* out_total_ms = nullptr
    );

    bool eval_sequence_nll(
        const std::vector<int32_t>& tokens,
        double& out_total_nll,
        double& out_mean_nll,
        double& out_ppl,
        uint64_t& out_top1,
        uint64_t& out_top5,
        uint64_t& out_scored,
        double& out_eval_ms,
        std::vector<float>* out_last_logits = nullptr
    );

private:
    struct HostLayerWeights {
        bool is_recurrent = false;
        const float* attn_norm = nullptr;
        const void* attn_qkv = nullptr;      DataType dt_qkv = DataType::GGUF_Q8_0;
        const void* attn_gate = nullptr;     DataType dt_gate = DataType::GGUF_Q8_0;
        const void* ssm_alpha = nullptr;     DataType dt_alpha = DataType::GGUF_Q8_0;
        const void* ssm_beta = nullptr;      DataType dt_beta = DataType::GGUF_Q8_0;
        const float* ssm_conv1d = nullptr;
        const float* ssm_a = nullptr;
        const float* ssm_dt_bias = nullptr;
        const float* ssm_norm = nullptr;
        const void* ssm_out = nullptr;       DataType dt_ssm_out = DataType::GGUF_Q8_0;

        const void* attn_q = nullptr;        DataType dt_q = DataType::GGUF_Q8_0;
        const void* attn_k = nullptr;        DataType dt_k = DataType::GGUF_Q8_0;
        const void* attn_v = nullptr;        DataType dt_v = DataType::GGUF_Q8_0;
        const float* attn_q_norm = nullptr;
        const float* attn_k_norm = nullptr;
        const void* attn_output = nullptr;   DataType dt_attn_out = DataType::GGUF_Q8_0;

        const float* post_attn_norm = nullptr;
        const float* ffn_gate_inp = nullptr;
        const float* ffn_gate_inp_shexp = nullptr;
        const void* ffn_gate_shexp = nullptr; DataType dt_sh_g = DataType::GGUF_Q8_0;
        const void* ffn_up_shexp = nullptr;   DataType dt_sh_u = DataType::GGUF_Q8_0;
        const void* ffn_down_shexp = nullptr; DataType dt_sh_d = DataType::GGUF_Q8_0;
        const uint8_t* ffn_gate_exps = nullptr;
        const uint8_t* ffn_up_exps = nullptr;
        const uint8_t* ffn_down_exps = nullptr;
        DataType dt_exps = DataType::MXFP4;
    };

    struct DeviceLayerWeights {
        bool on_cpu_tier = false;

        uint64_t attn_norm = 0;
        uint64_t attn_qkv = 0;
        uint64_t attn_gate = 0;
        uint64_t ssm_alpha = 0;
        uint64_t ssm_beta = 0;
        uint64_t ssm_conv1d = 0;
        uint64_t ssm_a = 0;
        uint64_t ssm_dt_bias = 0;
        uint64_t ssm_norm = 0;
        uint64_t ssm_out = 0;

        uint64_t attn_q = 0;
        uint64_t attn_k = 0;
        uint64_t attn_v = 0;
        uint64_t attn_q_norm = 0;
        uint64_t attn_k_norm = 0;
        uint64_t attn_output = 0;

        uint64_t post_attn_norm = 0;
        uint64_t ffn_gate_inp = 0;
        uint64_t ffn_gate_inp_shexp = 0;
        uint64_t ffn_gate_shexp = 0;
        uint64_t ffn_up_shexp = 0;
        uint64_t ffn_down_shexp = 0;

        bool experts_on_gpu = false;
        uint64_t ffn_gate_exps = 0;
        uint64_t ffn_up_exps = 0;
        uint64_t ffn_down_exps = 0;

        // Persistent O(1) states in VRAM
        uint64_t ssm_conv_hist = 0;
        uint64_t ssm_state = 0;
        uint64_t k_cache = 0;
        uint64_t v_cache = 0;
    };

    std::shared_ptr<MemoryTierManager> tier_mgr_;
    Qwen35MoeConfig cfg_;
    size_t max_ctx_ = 2048;
    size_t vram_reserve_mb_ = 448;
    size_t vram_budget_mb_ = 0;
    bool saee_active_ = false;
    bool valid_ = false;
    bool cuda_active_ = false;
    std::string error_msg_;
    std::string backend_name_ = "CPU-AVX2";

    const void* host_token_embd_ = nullptr;
    DataType dt_token_embd_ = DataType::GGUF_Q8_0;
    const void* host_output_w_ = nullptr;
    DataType dt_output_w_ = DataType::GGUF_Q8_0;
    const float* host_output_norm_ = nullptr;

    std::vector<HostLayerWeights> host_layers_;
    std::vector<DeviceLayerWeights> dev_layers_;

    uint64_t gate_exp_stride_bytes_ = 0;
    uint64_t down_exp_stride_bytes_ = 0;

    // Telemetry
    uint32_t gpu_moe_layers_ = 0;
    uint32_t cpu_overflow_moe_layers_ = 0;
    uint32_t streamed_nonexp_layers_ = 0;
    size_t model_total_bytes_ = 0;
    size_t vram_weights_bytes_ = 0;
    size_t vram_state_bytes_ = 0;
    size_t vram_total_bytes_ = 0;
    size_t vram_free_after_load_bytes_ = 0;
    double load_time_ms_ = 0.0;
    double last_ttft_ms_ = 0.0;
    double last_mean_tpot_ms_ = 0.0;
    double last_decode_tps_ = 0.0;

    // CUDA Driver API state (opaque, zero cudart dependency)
    struct CudaCtx;
    std::unique_ptr<CudaCtx> cuda_;

    // Host scratch buffers (shared across GPU overflow layers + CPU fallback)
    std::vector<float> h_x_;
    std::vector<float> h_post_norm_;
    std::vector<float> h_moe_out_;
    std::vector<uint32_t> h_topk_ids_;
    std::vector<float> h_topk_w_;
    std::vector<float> h_expert_swi_;
    std::vector<float> h_swi_all_;
    std::vector<float> h_expert_down_;
    std::vector<float> last_logits_;

    // CPU fallback persistent states (used only when !cuda_active_)
    std::vector<std::vector<float>> cpu_conv_hist_;
    std::vector<std::vector<float>> cpu_ssm_state_;
    std::vector<std::vector<float>> cpu_k_cache_;
    std::vector<std::vector<float>> cpu_v_cache_;

    // Persistent preallocated CPU scratch for zero-alloc multi-threaded AVX-512 tier execution
    std::vector<float> h_cpu_norm_;
    std::vector<float> h_cpu_attn_out_;
    std::vector<float> h_cpu_ffn_res_;
    std::vector<float> h_cpu_qkv_;
    std::vector<float> h_cpu_qkv_conv_;
    std::vector<float> h_cpu_z_gate_;
    std::vector<float> h_cpu_beta_;
    std::vector<float> h_cpu_alpha_;
    std::vector<float> h_cpu_qn_;
    std::vector<float> h_cpu_kn_;
    std::vector<float> h_cpu_ssm_out_;
    std::vector<float> h_cpu_gqa_q_full_;
    std::vector<float> h_cpu_gqa_k_;
    std::vector<float> h_cpu_gqa_v_;
    std::vector<float> h_cpu_gqa_qn_;
    std::vector<float> h_cpu_gqa_gate_;
    std::vector<float> h_cpu_gqa_pre_;
    std::vector<float> h_cpu_sh_swi_;
    std::vector<float> h_cpu_sh_out_;
    std::vector<float> h_cpu_r_logits_;
    std::vector<float> h_cpu_probs_;

    // Persistent worker pool for low-latency CPU overflow MoE execution (zero per-layer spawn cost)
    // Uses atomic spin-barrier during active forward/generate passes (~0.2 us wakeup) and sleeps
    // on pool_cv_ when idle (0% idle CPU).
    std::vector<std::thread> workers_;
    std::mutex pool_mu_;
    std::condition_variable pool_cv_;
    std::condition_variable pool_done_cv_;
    std::function<void(size_t, size_t)> pool_task_;
    size_t pool_total_items_ = 0;
    std::atomic<size_t> pool_done_count_{0};
    std::atomic<uint64_t> pool_gen_{0};
    std::atomic<bool> pool_spin_mode_{false};
    std::atomic<bool> pool_stop_{false};

    void start_worker_pool();
    void stop_worker_pool();
    void set_pool_spin_mode(bool active);
    void parallel_for(size_t total, const std::function<void(size_t, size_t)>& fn);

    void compute_cpu_layer_step(uint32_t layer_idx, size_t pos, bool already_spinning);
    bool parse_config(const ModelMetadata& metadata);
    bool bind_host_weights();
    bool init_cuda_and_upload();
    void release_cuda();
    void compute_cpu_overflow_moe(uint32_t layer_idx, const float* post_norm, const uint32_t* topk_ids, const float* topk_w, size_t num_selected, float* out_moe);
    void promote_hot_experts(size_t max_transfers = 0);
    void predict_next_horizon_experts(uint32_t current_layer, const float* hidden_state, size_t max_prefetch_per_layer);
    bool try_elastic_expand(size_t extra_slots);
    bool enqueue_async_expert_upload(uint32_t target_layer, uint32_t eid, int32_t slot);
    int32_t forward_token_cuda(int32_t token_id, size_t pos, float temperature, bool need_logits, bool download_logits);
    int32_t forward_token_cpu(int32_t token_id, size_t pos, float temperature, bool need_logits);

    // ExpertFlow + Predictive Weight Streaming (5-10 token horizon) + Elastic Tiering state
    uint32_t exp_cache_cap_ = 0;
    uint32_t exp_cache_used_ = 0;
    std::vector<std::vector<uint32_t>> exp_freq_;
    std::vector<std::vector<int32_t>> exp_slot_;
    std::vector<std::pair<int32_t, int32_t>> slot_owner_;
    uint64_t exp_cache_hits_ = 0;
    uint64_t exp_cache_lookups_ = 0;

    // Predictive Weight Streaming (hidden-state trajectory + lookahead router score across 5-10 tokens)
    size_t predictive_horizon_tokens_ = 8;
    std::vector<float> h_state_ema_;
    std::vector<float> h_lookahead_logits_;
    std::vector<std::vector<float>> exp_pred_score_;
    std::vector<std::vector<uint8_t>> exp_predicted_tag_;
    uint64_t predictive_prefetches_ = 0;
    uint64_t predictive_hits_ = 0;
    uint32_t prefetches_this_token_ = 0;

    // Elastic Tiering Management Mechanism (confidence streak -> dynamic VRAM slab expansion)
    uint32_t confidence_streak_ = 0;
    uint32_t elastic_expansions_ = 0;
    uint32_t max_elastic_slabs_ = 8;
    bool pinned_dma_active_ = false;
    bool dual_stream_overlap_active_ = false;
    bool gds_available_ = false;
    size_t dma_stage_cursor_ = 0;

    // Not All Experts Are Equal (arXiv:2402.14800) opt-in secondary expert skipping
    // Default 0.0 (disabled for exact parity). Set via NEXUS_EXPERT_SKIP_RATIO env var.
    float expert_skip_ratio_ = 0.0f;
    uint64_t experts_skipped_ = 0;
};

} // namespace nexus
