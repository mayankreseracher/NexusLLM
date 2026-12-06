#pragma once

#include "nexus_common.hpp"
#include "memory_tier.hpp"
#include "nexus_backend.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nexus {

// Configuration for FastMTP (Paper #9, arXiv:2509.18362):
// "FastMTP: Accelerating LLM Inference with Enhanced Multi-Token Prediction"
// Uses a SINGLE position-shared MTP head executed recursively across draft steps
// instead of separate per-position weights (mtp.0, mtp.1, ...).
struct FastMtpConfig {
    bool enabled = false;
    size_t num_draft_steps = 4;       // Recursive draft horizon K
    bool recursive_hidden_fusion = true; // Fuse normalized prev hidden state & token embedding
    float decay_beta = 0.6f;          // Exponential step decay factor (beta^k)
    float min_step_confidence = 0.0f; // Early stop if p_top1 * beta^k < threshold (0 = fixed depth)
    bool fallback_to_lm_head = true;  // Share verifier lm_head if no dedicated MTP head registered
};

// Resolved position-shared weight views (borrowed from MemoryTierManager / engine defaults).
struct FastMtpSharedWeights {
    const void* enorm = nullptr;
    DataType dt_enorm = DataType::FP32;

    const void* hnorm = nullptr;
    DataType dt_hnorm = DataType::FP32;

    // Optional [hidden_size, 2 * hidden_size] concatenation projection (DeepSeek/Qwen MTP style)
    const void* eh_proj = nullptr;
    DataType dt_eh_proj = DataType::FP32;

    // Single position-shared MTP logits head [vocab_size, hidden_size]
    const void* shared_head = nullptr;
    DataType dt_shared_head = DataType::FP32;
};

// Output of FastMTP recursive draft generation.
struct FastMtpDraftResult {
    std::vector<int32_t> tokens;
    std::vector<float> step_confidences; // Weighted confidence (prob * beta^k) per step
};

// Stateless utility implementing FastMTP weight resolution, hidden+embedding fusion,
// recursive shared-head drafting, and exponential-decay loss weighting.
class FastMtpEngine {
public:
    // Resolve the single position-shared MTP weight set from MemoryTierManager (falling back to LM head if enabled).
    static FastMtpSharedWeights resolve_shared_weights(
        MemoryTierManager* tier_mgr,
        const void* default_lm_head,
        bool fallback_to_lm_head
    );

    // Decode a single embedding row for token_idx across FP32/FP16/GGUF dtypes.
    static void decode_embedding_row(
        const void* emb_table,
        DataType dtype,
        size_t token_idx,
        size_t hidden_size,
        float* out
    );

    // Fuse current hidden state h [hidden_size] with embedded token e [hidden_size] into h_out [hidden_size].
    static void fuse_hidden_and_embedding(
        const float* prev_hidden,
        const float* tok_embedding,
        const FastMtpSharedWeights& weights,
        size_t hidden_size,
        float rms_norm_eps,
        INexusComputeBackend* backend,
        std::vector<float>& scratch_norm_e,
        std::vector<float>& scratch_norm_h,
        std::vector<float>& scratch_concat,
        std::vector<float>& h_out
    );

    // Compute FastMTP exponential-decay weighted loss across recursive steps:
    // L = sum_{k=0}^{K-1} beta^k * step_losses[k]
    static float compute_decay_weighted_loss(
        const std::vector<float>& step_losses,
        float decay_beta
    );
};

} // namespace nexus
