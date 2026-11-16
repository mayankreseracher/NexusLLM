#include "moe_router.hpp"
#include <numeric>
#include <iostream>
#include <algorithm>
#include <cmath>

namespace nexus {

MoEExpertRouter::MoEExpertRouter(uint32_t num_experts, uint32_t top_k, std::shared_ptr<MemoryTierManager> tier_mgr)
    : num_experts_(num_experts), top_k_(top_k), tier_mgr_(tier_mgr) {}

MoERoutingDecision MoEExpertRouter::route_token(const float* x, const float* W_r, size_t d_model) {
    MoERoutingDecision decision;
    decision.raw_logits.resize(num_experts_);

    // 1. Logits = W_r @ x
    for (uint32_t e = 0; e < num_experts_; ++e) {
        float sum = 0.0f;
        const float* row = W_r + (e * d_model);
        for (size_t c = 0; c < d_model; ++c) {
            sum += row[c] * x[c];
        }
        decision.raw_logits[e] = sum;
    }

    // 2. Softmax across all num_experts_ (Convention C1)
    float max_logit = *std::max_element(decision.raw_logits.begin(), decision.raw_logits.end());
    std::vector<float> exp_logits(num_experts_);
    float sum_exp = 0.0f;
    for (uint32_t e = 0; e < num_experts_; ++e) {
        exp_logits[e] = std::exp(decision.raw_logits[e] - max_logit);
        sum_exp += exp_logits[e];
    }
    std::vector<float> probs(num_experts_);
    for (uint32_t e = 0; e < num_experts_; ++e) {
        probs[e] = exp_logits[e] / sum_exp;
    }

    // 3. Top-k selection by probability value
    // Ties broken by lowest index first (stable sort matching torch.topk)
    std::vector<uint32_t> indices(num_experts_);
    for (uint32_t i = 0; i < num_experts_; ++i) indices[i] = i;
    std::stable_sort(indices.begin(), indices.end(), [&](uint32_t a, uint32_t b) {
        return probs[a] > probs[b];
    });

    decision.selected_expert_ids.resize(top_k_);
    decision.routing_weights.resize(top_k_);

    // 4. Renormalize top-k probabilities (Convention C4)
    float sum_top = 0.0f;
    for (uint32_t k = 0; k < top_k_; ++k) {
        uint32_t exp_id = indices[k];
        decision.selected_expert_ids[k] = exp_id;
        sum_top += probs[exp_id];
    }

    for (uint32_t k = 0; k < top_k_; ++k) {
        decision.routing_weights[k] = probs[decision.selected_expert_ids[k]] / sum_top;
    }

    return decision;
}

MoERoutingDecision MoEExpertRouter::route_token_sigmoid(const float* x, const float* W_r, size_t d_model) {
    MoERoutingDecision decision;
    decision.raw_logits.resize(num_experts_);
    std::vector<float> sig_scores(num_experts_);

    for (uint32_t e = 0; e < num_experts_; ++e) {
        float sum = 0.0f;
        const float* row = W_r + (e * d_model);
        for (size_t c = 0; c < d_model; ++c) {
            sum += row[c] * x[c];
        }
        decision.raw_logits[e] = sum;
        sig_scores[e] = 1.0f / (1.0f + std::exp(-sum));
    }

    std::vector<uint32_t> indices(num_experts_);
    for (uint32_t i = 0; i < num_experts_; ++i) indices[i] = i;
    std::stable_sort(indices.begin(), indices.end(), [&](uint32_t a, uint32_t b) {
        return sig_scores[a] > sig_scores[b];
    });

    decision.selected_expert_ids.resize(top_k_);
    decision.routing_weights.resize(top_k_);

    float sum_top = 0.0f;
    for (uint32_t k = 0; k < top_k_; ++k) {
        uint32_t exp_id = indices[k];
        decision.selected_expert_ids[k] = exp_id;
        sum_top += sig_scores[exp_id];
    }

    for (uint32_t k = 0; k < top_k_; ++k) {
        decision.routing_weights[k] = sig_scores[decision.selected_expert_ids[k]] / sum_top;
    }

    return decision;
}

std::vector<MoERoutingDecision> MoEExpertRouter::route_tokens(const float* gate_logits, size_t batch_size) {
    std::vector<MoERoutingDecision> decisions(batch_size);

    for (size_t b = 0; b < batch_size; ++b) {
        const float* logits = gate_logits + (b * num_experts_);
        decisions[b].raw_logits.assign(logits, logits + num_experts_);

        // Softmax across all experts
        float max_logit = *std::max_element(logits, logits + num_experts_);
        std::vector<float> probs(num_experts_);
        float sum_exp = 0.0f;
        for (uint32_t e = 0; e < num_experts_; ++e) {
            probs[e] = std::exp(logits[e] - max_logit);
            sum_exp += probs[e];
        }
        for (uint32_t e = 0; e < num_experts_; ++e) {
            probs[e] /= sum_exp;
        }

        std::vector<uint32_t> indices(num_experts_);
        for (uint32_t i = 0; i < num_experts_; ++i) indices[i] = i;
        std::stable_sort(indices.begin(), indices.end(), [&](uint32_t i1, uint32_t i2) {
            return probs[i1] > probs[i2];
        });

        decisions[b].selected_expert_ids.resize(top_k_);
        decisions[b].routing_weights.resize(top_k_);

        float sum_top = 0.0f;
        for (size_t k = 0; k < top_k_; ++k) {
            uint32_t exp_id = indices[k];
            decisions[b].selected_expert_ids[k] = exp_id;
            sum_top += probs[exp_id];
        }

        for (size_t k = 0; k < top_k_; ++k) {
            decisions[b].routing_weights[k] = probs[decisions[b].selected_expert_ids[k]] / sum_top;
        }
    }

    return decisions;
}

NexusStatus MoEExpertRouter::ensure_active_experts(uint32_t layer_idx, const std::vector<uint32_t>& active_expert_ids) {
    if (!tier_mgr_) return NexusStatus::SUCCESS;
    for (uint32_t expert_id : active_expert_ids) {
        std::string expert_prefix = "layers." + std::to_string(layer_idx) + ".experts." + std::to_string(expert_id);
        tier_mgr_->activate_parameter(expert_prefix + ".gate_proj.weight");
        tier_mgr_->activate_parameter(expert_prefix + ".up_proj.weight");
        tier_mgr_->activate_parameter(expert_prefix + ".down_proj.weight");
    }
    return NexusStatus::SUCCESS;
}

void MoEExpertRouter::prefetch_next_layer_experts(uint32_t next_layer_idx, const std::vector<uint32_t>& historical_experts) {
    if (!tier_mgr_) return;
    for (uint32_t expert_id : historical_experts) {
        std::string expert_prefix = "layers." + std::to_string(next_layer_idx) + ".experts." + std::to_string(expert_id);
        tier_mgr_->prefetch_parameter_async(expert_prefix + ".gate_proj.weight");
    }
}

} // namespace nexus
