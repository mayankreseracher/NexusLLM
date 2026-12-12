#pragma once

#include "nexus_common.hpp"
#include "memory_tier.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace nexus {

struct MoERoutingDecision {
    std::vector<uint32_t> selected_expert_ids; // top-k indices
    std::vector<float> routing_weights;        // top-k renormalized weights (sum = 1.0)
    std::vector<float> raw_logits;             // full router logits across all experts
};

// DeepSeekMoE (arXiv:2401.06066, manifest id 92, Bucket 4):
// Fine-grained expert segmentation + shared expert isolation (Sec. 3.1-3.2).
struct DeepSeekMoEConfig {
    bool enabled = false;             // Default-off
    uint32_t num_shared_experts = 2;  // Always-active shared experts (weight = 1.0)
    uint32_t num_routed_experts = 64; // Fine-grained routed experts
    uint32_t top_k_routed = 6;        // Top-K_r routed experts per token
};

struct DeepSeekMoERoutingDecision {
    std::vector<uint32_t> shared_expert_ids; // Always [0 .. num_shared_experts - 1]
    std::vector<float> shared_weights;       // Always 1.0f per shared expert
    MoERoutingDecision routed;               // Top-K_r routed experts (renormalized)
};

class MoEExpertRouter {
public:
    MoEExpertRouter(uint32_t num_experts = 90, uint32_t top_k = 8, std::shared_ptr<MemoryTierManager> tier_mgr = nullptr);

    // Compute top-k routing decision for a single token x given router matrix W_r [num_experts, d_model]
    // Follows Convention C1: softmax over all expert logits -> top-k selection -> renorm by sum of top-k
    // Tie-breaking: lowest index first (stable sort matching torch.topk)
    MoERoutingDecision route_token(const float* x, const float* W_r, size_t d_model);

    // Sigmoid routing variant for Gate 6 / convention comparison
    MoERoutingDecision route_token_sigmoid(const float* x, const float* W_r, size_t d_model);

    // Compute top-k routing decisions for a batch of tokens given precomputed gating logits
    std::vector<MoERoutingDecision> route_tokens(const float* gate_logits, size_t batch_size);

    // DeepSeekMoE (arXiv:2401.06066, manifest id 92, Bucket 4):
    // Shared expert isolation + fine-grained top-K_r routed expert selection.
    DeepSeekMoERoutingDecision route_deepseek_moe(
        const float* x,
        const float* W_r,
        size_t d_model,
        const DeepSeekMoEConfig& cfg = DeepSeekMoEConfig{}
    );

    // Stream the required experts into Tier 0 active buffers, keeping inactive ones in Tier 1 RAM
    NexusStatus ensure_active_experts(uint32_t layer_idx, const std::vector<uint32_t>& active_expert_ids);

    // Predictive prefetching for next layer's probable experts based on temporal locality
    void prefetch_next_layer_experts(uint32_t next_layer_idx, const std::vector<uint32_t>& historical_experts);

    uint32_t get_num_experts() const { return num_experts_; }
    uint32_t get_top_k() const { return top_k_; }

private:
    uint32_t num_experts_;
    uint32_t top_k_;
    std::shared_ptr<MemoryTierManager> tier_mgr_;
    std::unordered_set<uint32_t> currently_active_experts_;
};

} // namespace nexus
