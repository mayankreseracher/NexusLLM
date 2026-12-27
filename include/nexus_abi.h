#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(_WIN64)
    #ifdef NEXUS_BUILD_DLL
        #define NEXUS_API __declspec(dllexport)
    #else
        #define NEXUS_API __declspec(dllimport)
    #endif
#else
    #define NEXUS_API __attribute__((visibility("default")))
#endif

typedef void* NexusEngineHandle;
typedef void* NexusTierMgrHandle;
typedef void* NexusModelLoaderHandle;

typedef struct {
    size_t tier0_allocated_bytes;
    size_t tier0_capacity_bytes;
    size_t tier1_host_ram_bytes;
    size_t tier1_inactive_bytes;
    size_t bytes_transferred_tier1_to_tier0;
    size_t prefetch_hits;
    size_t prefetch_misses;
    double pcie_bandwidth_gbps;
    double prefix_cache_hit_rate;
} NexusLocalMemoryStats;

typedef struct {
    uint32_t os_type;            // 0=Windows, 1=macOS, 2=Ubuntu/Debian, 3=RHEL/CentOS, 4=Fedora, 5=Arch, 6=Alpine, 7=Generic Linux, 8=POSIX
    char os_name[64];
    char cpu_arch[32];
    uint32_t vector_isa;         // 0=Scalar, 1=NEON, 2=AVX2+FMA, 3=AVX512
    char vector_isa_name[32];
    uint32_t is_unified_memory;  // 1 if Apple Silicon UMA / APU, 0 if discrete PCIe
    uint32_t has_transparent_hugepages; // 1 if Linux THP enabled
    uint32_t hardware_concurrency;
    double theoretical_bandwidth_gbps;
    char performance_tier_desc[128];
} NexusPlatformInfo;

typedef struct {
    uint32_t device_type;       // 0=CPU, 1=CUDA, 2=Apple Silicon Metal, 3=AMD ROCm, 4=Intel Arc SYCL, 5=OpenCL
    char device_name[64];
    char vendor[64];
    char architecture[32];
    uint32_t is_unified_memory;
    uint32_t supports_fp16;
    uint32_t supports_int4;
    char driver_version[64];
    char description[128];
} NexusDeviceInfo;

// Error codes
#ifndef __cplusplus
#define NEXUS_ERR_MISSING_TENSOR -4
#endif

// Lifecycle
NEXUS_API NexusEngineHandle nexus_create_engine(size_t tier0_bytes, size_t tier1_bytes, size_t max_kv_blocks);
NEXUS_API void nexus_destroy_engine(NexusEngineHandle engine);

// Platform & Hardware Capability Discovery
NEXUS_API void nexus_get_platform_info(NexusPlatformInfo* out_info);

// Hardware Accelerator Backend Management (Phase 5: CUDA, Apple Silicon Metal/CuMetal, AMD ROCm, Intel Arc SYCL)
NEXUS_API uint32_t nexus_get_available_device_count(void);
NEXUS_API int32_t nexus_get_device_info(uint32_t device_idx, NexusDeviceInfo* out_info);
NEXUS_API int32_t nexus_set_compute_device(NexusEngineHandle engine, const char* device_name);
NEXUS_API const char* nexus_get_active_device_name(NexusEngineHandle engine);

// Overlapped Double-Buffering Layer Prefetch (Phase 4)
NEXUS_API int32_t nexus_prefetch_layer_index(NexusEngineHandle engine, uint32_t layer_idx);
NEXUS_API int32_t nexus_deactivate_layer_index(NexusEngineHandle engine, uint32_t layer_idx);

// Model loading
NEXUS_API int32_t nexus_load_model_auto(NexusEngineHandle engine, const char* filepath);
NEXUS_API int32_t nexus_get_loaded_tensor_count(NexusEngineHandle engine);
NEXUS_API const char* nexus_get_model_architecture(NexusEngineHandle engine);

// Memory tiering & Inactive RAM paging
NEXUS_API int32_t nexus_prefetch_layer(NexusEngineHandle engine, const char* layer_name);
NEXUS_API int32_t nexus_deactivate_layer(NexusEngineHandle engine, const char* layer_name);
NEXUS_API void* nexus_get_active_buffer(NexusEngineHandle engine, const char* tensor_name);

// Inference execution & continuous batching
NEXUS_API int32_t nexus_submit_request(NexusEngineHandle engine, 
                                      const char* request_id, 
                                      const int32_t* prompt_tokens, 
                                      size_t prompt_len, 
                                      size_t max_new_tokens);

NEXUS_API int32_t nexus_step_continuous_batch(NexusEngineHandle engine, 
                                             char** out_finished_ids, 
                                             int32_t* out_tokens, 
                                             size_t max_out);

NEXUS_API int32_t nexus_abort_request(NexusEngineHandle engine, const char* request_id);

// Direct Model Forward Pass & Sampling (Embedding -> [RMSNorm -> QKV -> RoPE -> FlashAttention -> Wo -> RMSNorm -> SwiGLU]xL -> FinalRMSNorm -> LM Head -> Sample)
NEXUS_API int32_t nexus_forward_token(NexusEngineHandle engine, int32_t current_token, size_t position, float temperature);
NEXUS_API int32_t nexus_forward_sequence(NexusEngineHandle engine, const int32_t* prompt_tokens, size_t num_tokens, float temperature);

// Speculative Decoding Verification (Medusa / EAGLE-2 / MTP)
NEXUS_API int32_t nexus_step_speculative_verify(
    NexusEngineHandle engine,
    int32_t current_token,
    size_t position,
    const int32_t* draft_tokens,
    size_t num_drafts,
    int32_t* out_accepted_tokens,
    size_t* out_num_accepted,
    int32_t* out_correction_token
);

// Mathematical Verification: Computes max absolute difference between FlashAttention Tiled Online Softmax and Naive Attention
NEXUS_API float nexus_verify_flash_attention(void);

// Spin Sparse Attention Verification: Computes max absolute difference between Spin Sparse Attention and Naive Attention
NEXUS_API float nexus_verify_spin_sparse_attention(void);

// Memory Partition & Bucketed LRU Verification ABI
NEXUS_API int32_t nexus_verify_partition_and_bucketed_lru(void);

// Local hardware memory accounting (strictly offline / zero telemetry)
NEXUS_API void nexus_get_memory_stats(NexusEngineHandle engine, NexusLocalMemoryStats* out_stats);

// Direct SIMD Quantized Kernel Execution
NEXUS_API void nexus_fused_gemv_int4(const uint32_t* W_packed, 
                                    const float* x, 
                                    const float* scales, 
                                    const float* zeros, 
                                    float* y, 
                                    size_t rows, 
                                    size_t cols, 
                                    size_t group_size);

NEXUS_API void nexus_fused_gemv_fp8(const uint8_t* W_fp8, 
                                   const float* x, 
                                   float* y, 
                                   size_t rows, 
                                   size_t cols, 
                                   float scale);

// ============================================================================
// Multi-GPU / Multi-Device Tensor Parallelism (Megatron-LM Col/Row + GQA)
// ============================================================================
typedef struct {
    uint32_t tp_size;
    uint32_t enabled;
    char collective_backend[64];
    uint32_t hardware_collective_available;
    size_t total_model_weight_bytes;
    size_t per_rank_weight_bytes;
    size_t per_rank_kv_bytes;
    double weight_memory_reduction_ratio;
    uint64_t total_allreduce_calls;
    uint64_t total_allreduce_bytes;
    uint64_t total_allgather_calls;
    uint64_t total_allgather_bytes;
    double last_step_comm_us;
    double last_step_compute_us;
} NexusTPStats;

NEXUS_API int32_t nexus_enable_tensor_parallel(NexusEngineHandle engine,
                                               uint32_t tp_size,
                                               const char* collective_backend);
NEXUS_API void nexus_get_tp_stats(NexusEngineHandle engine, NexusTPStats* out_stats);
NEXUS_API int32_t nexus_verify_tensor_parallel(uint32_t tp_size);

// ============================================================================
// Post-Training Evaluation & Serving Latency Telemetry APIs
// ============================================================================
typedef struct {
    double total_nll;
    double mean_nll;
    double perplexity;
    uint64_t top1_matches;
    uint64_t top5_matches;
    uint64_t num_scored_tokens;
    double eval_ms;
    double prefill_tps;
} NexusEvalStats;

typedef struct {
    double ttft_ms;
    double mean_tpot_ms;
    double prefill_tps;
    double decode_tps;
    double total_ms;
    uint32_t generated_count;
} NexusGenTiming;

NEXUS_API uint32_t nexus_get_vocab_size(NexusEngineHandle engine);
NEXUS_API int32_t nexus_get_last_logits(NexusEngineHandle engine,
                                        float* out_logits,
                                        size_t max_logits);
NEXUS_API int32_t nexus_eval_sequence_nll(NexusEngineHandle engine,
                                          const int32_t* tokens,
                                          size_t num_tokens,
                                          NexusEvalStats* out_stats,
                                          float* out_last_logits,
                                          size_t max_logits);
NEXUS_API int32_t nexus_generate_tokens(NexusEngineHandle engine,
                                        const int32_t* prompt_tokens,
                                        size_t prompt_len,
                                        size_t max_new_tokens,
                                        float temperature,
                                        int32_t eos_token_id,
                                        int32_t* out_tokens,
                                        NexusGenTiming* out_timing);

// Hybrid CUDA-PTX / CPU MoE runtime telemetry & state reset (Qwen3.5/3.6 MoE)
typedef struct {
    uint32_t active;
    uint32_t cuda_active;
    char backend_name[64];
    uint32_t num_layers;
    uint32_t gpu_moe_layers;
    uint32_t cpu_overflow_moe_layers;
    size_t vram_weights_bytes;
    size_t vram_state_bytes;
    size_t vram_total_bytes;
    size_t vram_free_after_load_bytes;
    double load_time_ms;
    double last_ttft_ms;
    double last_mean_tpot_ms;
    double last_decode_tps;
    uint32_t streamed_nonexp_layers;
    uint32_t hot_expert_cache_slots;
    size_t model_total_bytes;
    double vram_reduction_pct;
    uint64_t predictive_prefetches;
    uint64_t predictive_hits;
    uint32_t elastic_expansions;
    uint32_t pinned_dma_active;
    uint32_t dual_stream_overlap_active;
} NexusHybridStats;

NEXUS_API void nexus_reset_state(NexusEngineHandle engine);
NEXUS_API void nexus_get_hybrid_stats(NexusEngineHandle engine, NexusHybridStats* out_stats);
NEXUS_API int32_t nexus_load_model_with_options(NexusEngineHandle engine,
                                                const char* filepath,
                                                size_t max_ctx,
                                                size_t vram_reserve_mb,
                                                uint32_t force_cpu);
NEXUS_API int32_t nexus_load_model_managed(NexusEngineHandle engine,
                                           const char* filepath,
                                           size_t max_ctx,
                                           size_t vram_reserve_mb,
                                           size_t vram_budget_mb,
                                           uint32_t force_cpu);

// Multi-GPU CUDA topology queries
NEXUS_API int32_t nexus_get_cuda_device_count(void);
NEXUS_API int32_t nexus_can_devices_access_peer(int32_t dev_a, int32_t dev_b);

// Research Optimization Suite runtime wiring
NEXUS_API void nexus_configure_research_suite(NexusEngineHandle engine, uint32_t enable_all);
NEXUS_API uint32_t nexus_get_active_research_paper_count(NexusEngineHandle engine);

#ifdef __cplusplus
}
#endif
