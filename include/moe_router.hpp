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

// Switch Transformers (arXiv:2101.03961, manifest id 93, Bucket 4):
// Top-1 routing (no renorm), expert capacity factor token dropping, and aux load-balancing loss (Sec. 2.1).
struct SwitchConfig {
    bool enabled = false;           // Default-off
    float capacity_factor = 1.25f;  // C = ceil((T / N) * capacity_factor)
    float aux_loss_alpha = 0.01f;   // Auxiliary load-balancing loss weight
};

struct SwitchRoutingResult {
    std::vector<uint32_t> expert_ids; // Top-1 expert per token
    std::vector<float> gate_weights;  // Raw softmax prob p_i(x) (0.0f if dropped)
    std::vector<bool> dropped;        // True if expert capacity C was exceeded
    uint32_t expert_capacity = 0;     // Computed capacity C
    float aux_loss = 0.0f;            // alpha * N * sum(f_i * P_i)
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

    // Switch Transformers (arXiv:2101.03961, manifest id 93, Bucket 4):
    // Top-1 routing with capacity factor and auxiliary load-balancing loss.
    SwitchRoutingResult route_switch_batch(
        const float* gate_logits,
        size_t batch_size,
        const SwitchConfig& cfg = SwitchConfig{}
    );

    // Not All Experts are Equal (arXiv:2402.14800, manifest id 95, Bucket 4):
    // Dynamic expert skipping when secondary routing weight is below threshold * primary (Sec. 3).
    struct ExpertSkippingConfig {
        bool enabled = false;             // Default-off
        float skip_ratio_threshold = 0.3f; // Skip expert k>0 if w_k < threshold * w_0
    };

    MoERoutingDecision route_with_expert_skipping(
        const float* x,
        const float* W_r,
        size_t d_model,
        const ExpertSkippingConfig& cfg
    );

    // ExpertFlow (arXiv:2410.17954, manifest id 96, Bucket 4):
    // Predictive expert caching and locality-aware token scheduling (Sec. 3).
    struct ExpertFlowConfig {
        bool enabled = false;        // Default-off
        size_t cache_capacity = 4;   // Max hot experts cached in GPU HBM
    };

    std::vector<size_t> schedule_tokens_by_expert_locality(
        const std::vector<uint32_t>& token_primary_experts,
        const std::unordered_set<uint32_t>& cached_experts,
        const ExpertFlowConfig& cfg
    ) const;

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


// Enhancing Multilingual ASR with MoE and Dynamic Downsampling
// (arXiv:2606.10439, manifest id 94, Bucket 4):
// Dynamic downsampling before expert routing: high-confidence frames are
// merged more aggressively (larger factor), low-confidence frames stay
// fine-grained (Sec. 3).
struct AsrDownsampleConfig {
    bool enabled = false;  // Default-off
    int max_factor = 4;
};

int asr_moe_downsample_factor(float router_confidence, const AsrDownsampleConfig& cfg);


// Mixture-of-Experts Models in Vision: Routing, Optimization, Generalization
// (arXiv:2601.15021, manifest id 97, Bucket 4):
// Routing-balance diagnostic: normalized entropy of the expert load
// distribution (1.0 = perfectly balanced) (Sec. 3).
struct VisionMoeBalanceConfig {
    bool enabled = false;  // Default-off
};

float vision_moe_load_entropy(const std::vector<float>& expert_loads, const VisionMoeBalanceConfig& cfg);


// GEM: Graph-Enhanced Mixture-of-Experts (arXiv:2605.04449, manifest id 98, Bucket 4):
// Graph smoothing of routing weights over the expert-similarity graph:
// w' = (1-alpha) w + alpha * mean(neighbors) (Sec. 3).
struct GemConfig {
    bool enabled = false;  // Default-off
    float alpha = 0.3f;
};

std::vector<float> gem_graph_smooth(
    const std::vector<float>& weights,
    const std::vector<std::vector<size_t>>& neighbors,
    const GemConfig& cfg
);


// Task-Conditioned Routing Signatures (arXiv:2603.11114, manifest id 99, Bucket 4):
// A task signature vector routes to the experts whose centroids have the
// highest cosine similarity with the signature (Sec. 3).
struct TaskSignatureConfig {
    bool enabled = false;  // Default-off
    size_t top_k = 2;
};

std::vector<size_t> task_signature_topk(
    const std::vector<float>& task_signature,
    const std::vector<float>& expert_centroids,  // [num_experts x dim]
    size_t dim,
    const TaskSignatureConfig& cfg
);


// Bayesian Mixture of Experts (arXiv:2511.08968, manifest id 100, Bucket 4):
// Predictive uncertainty from expert disagreement: mean per-dimension
// variance across expert predictions (Sec. 3).
struct BayesianMoeConfig {
    bool enabled = false;  // Default-off
};

float bayesian_moe_uncertainty(
    const std::vector<std::vector<float>>& expert_predictions,
    const BayesianMoeConfig& cfg
);


// Canonical top-k MoE routing (survey core, arXiv:2507.11181, manifest id 101, Bucket 4):
// Per-token top-k expert selection by router logit with deterministic
// tie-breaking (Sec. 2).
struct CanonicalTopkConfig {
    bool enabled = false;  // Default-off
    size_t top_k = 2;
};

std::vector<std::vector<size_t>> canonical_topk_route(
    const std::vector<float>& router_logits,  // [num_tokens x num_experts]
    size_t num_experts,
    const CanonicalTopkConfig& cfg
);


// LEMoE: Mixture of Experts Adaptor for Lifelong Model Editing
// (arXiv:2406.20030, manifest id 102, Bucket 4):
// Edit-locality routing: tokens whose edit-scope score clears the threshold
// are routed to edit experts, everything else to the frozen base (Sec. 3).
struct LemoeConfig {
    bool enabled = false;  // Default-off
    float edit_threshold = 0.7f;
};

std::vector<bool> lemoe_edit_mask(
    const std::vector<float>& edit_scope_scores,
    const LemoeConfig& cfg
);


// EvoMoE: Expert Evolution in Mixture of Experts (arXiv:2505.23830, manifest id 103, Bucket 4):
// Usage-driven expert evolution: experts whose EMA usage falls below the
// retirement threshold are deactivated; the most-used expert never retires (Sec. 3).
struct EvomoeConfig {
    bool enabled = false;  // Default-off
    float retire_threshold = 0.02f;  // Fraction of total usage
};

std::vector<bool> evomoe_active_mask(
    const std::vector<float>& expert_usages,
    const EvomoeConfig& cfg
);


// Simple Enterprise LLM Architecture: retrieval expert selection
// (arXiv:2407.06718, manifest id 104, Bucket 4):
// Select the expert with the highest retrieval relevance; fall back to the
// base expert when no retrieved expert clears the relevance threshold (Sec. 3).
struct EnterpriseExpertConfig {
    bool enabled = false;  // Default-off
    float relevance_threshold = 0.5f;
    int fallback_expert = 0;
};

int enterprise_select_expert(
    const std::vector<float>& retrieval_relevance,
    const EnterpriseExpertConfig& cfg
);


// WDMoE: Wireless Distributed MoE - expert placement (arXiv:2405.03131, manifest id 105, Bucket 4):
// Place each expert on the node minimizing its access latency (Sec. 3).
struct WdmoePlaceConfig {
    bool enabled = false;  // Default-off
};

std::vector<size_t> wdmoe_place_experts(
    const std::vector<float>& latency_expert_node,  // [num_experts x num_nodes]
    size_t num_nodes,
    const WdmoePlaceConfig& cfg
);


// WDMoE: Wireless Distributed Mixture of Experts - latency-aware routing
// (arXiv:2411.06681, manifest id 106, Bucket 4):
// Route to argmax(score - lambda * normalized_latency) (Sec. 3).
struct WdmoeRouteConfig {
    bool enabled = false;  // Default-off
    float latency_weight = 0.5f;
};

int wdmoe_select_expert(
    const std::vector<float>& router_scores,
    const std::vector<float>& expert_latencies,
    const WdmoeRouteConfig& cfg
);


// FactorLLM: Factorizing Knowledge via Mixture of Experts
// (arXiv:2408.11855, manifest id 107, Bucket 4):
// Knowledge-factor combination: output is the router-weighted sum of
// factor (expert) vectors (Sec. 3).
struct FactorLlmConfig {
    bool enabled = false;  // Default-off
};

std::vector<float> factorllm_combine(
    const std::vector<float>& factor_weights,
    const std::vector<float>& factor_vectors,  // [num_factors x dim]
    size_t dim,
    const FactorLlmConfig& cfg
);


// SciDFM: MoE LLM for Science - domain-conditioned routing
// (arXiv:2409.18412, manifest id 108, Bucket 4):
// Deterministic domain expert-subset mask: each domain enables a sparse
// pseudo-random subset of experts (Sec. 3).
struct SciDfmConfig {
    bool enabled = false;  // Default-off
};

std::vector<bool> scidfm_domain_mask(size_t domain_id, size_t num_experts, const SciDfmConfig& cfg);


// MoELoRA: Contrastive Learning Guided MoE on Parameter-Efficient Tuning
// (arXiv:2402.12851, manifest id 109, Bucket 4):
// Contrastive LoRA-expert selection: pick the expert maximizing the margin
// between its task similarity and the mean similarity of the others (Sec. 3).
struct MoeloraConfig {
    bool enabled = false;  // Default-off
};

int moelora_select_expert(
    const std::vector<float>& task_similarities,
    const MoeloraConfig& cfg
);


// Mixture of Experts for Network Optimization (arXiv:2402.09756, manifest id 110, Bucket 4):
// Congestion-aware expert routing: penalize experts by their current
// network load, score/(1+load) (Sec. 3).
struct NetmoeConfig {
    bool enabled = false;  // Default-off
};

int netmoe_select_expert(
    const std::vector<float>& router_scores,
    const std::vector<float>& expert_loads,
    const NetmoeConfig& cfg
);

} // namespace nexus
