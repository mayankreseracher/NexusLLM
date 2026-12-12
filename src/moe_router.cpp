#include "moe_router.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>

namespace nexus {

namespace {

// Mixtral of Experts (arXiv:2401.04088, manifest id 91, Bucket 4):
// Softmax over all expert logits -> top-k selection -> renormalization of top-k weights (Sec. 2.1).
void select_and_renormalize_topk(const std::vector<float>& scores,
                                 uint32_t top_k,
                                 MoERoutingDecision& decision) {
    const uint32_t n = static_cast<uint32_t>(scores.size());
    const uint32_t k_eff = std::min(top_k, n);
    if (k_eff == 0) {
        decision.selected_expert_ids.clear();
        decision.routing_weights.clear();
        return;
    }

    std::vector<uint32_t> indices(n);
    for (uint32_t i = 0; i < n; ++i) indices[i] = i;
    std::stable_sort(indices.begin(), indices.end(), [&](uint32_t a, uint32_t b) {
        const float sa = scores[a];
        const float sb = scores[b];
        const bool fa = std::isfinite(sa);
        const bool fb = std::isfinite(sb);
        if (fa != fb) return fa; // finite scores always precede non-finite
        if (!fa && !fb) return false;
        return sa > sb;
    });

    decision.selected_expert_ids.resize(k_eff);
    decision.routing_weights.resize(k_eff);

    float sum_top = 0.0f;
    for (uint32_t k = 0; k < k_eff; ++k) {
        uint32_t exp_id = indices[k];
        decision.selected_expert_ids[k] = exp_id;
        if (std::isfinite(scores[exp_id])) {
            sum_top += scores[exp_id];
        }
    }

    if (sum_top <= 0.0f || !std::isfinite(sum_top)) {
        const float uniform_w = 1.0f / static_cast<float>(k_eff);
        for (uint32_t k = 0; k < k_eff; ++k) {
            decision.routing_weights[k] = uniform_w;
        }
    } else {
        for (uint32_t k = 0; k < k_eff; ++k) {
            decision.routing_weights[k] = scores[decision.selected_expert_ids[k]] / sum_top;
        }
    }
}

void compute_softmax(const float* logits, uint32_t n, std::vector<float>& probs) {
    probs.resize(n);
    float max_logit = -std::numeric_limits<float>::infinity();
    for (uint32_t e = 0; e < n; ++e) {
        if (std::isfinite(logits[e]) && logits[e] > max_logit) {
            max_logit = logits[e];
        }
    }
    if (!std::isfinite(max_logit)) {
        const float uniform_p = 1.0f / static_cast<float>(n);
        std::fill(probs.begin(), probs.end(), uniform_p);
        return;
    }

    float sum_exp = 0.0f;
    for (uint32_t e = 0; e < n; ++e) {
        float val = std::isfinite(logits[e]) ? std::exp(logits[e] - max_logit) : 0.0f;
        probs[e] = val;
        sum_exp += val;
    }
    if (sum_exp <= 0.0f || !std::isfinite(sum_exp)) {
        const float uniform_p = 1.0f / static_cast<float>(n);
        std::fill(probs.begin(), probs.end(), uniform_p);
    } else {
        const float inv_sum = 1.0f / sum_exp;
        for (uint32_t e = 0; e < n; ++e) {
            probs[e] *= inv_sum;
        }
    }
}

} // namespace

MoEExpertRouter::MoEExpertRouter(uint32_t num_experts, uint32_t top_k, std::shared_ptr<MemoryTierManager> tier_mgr)
    : num_experts_(num_experts), top_k_(top_k), tier_mgr_(tier_mgr) {}

MoERoutingDecision MoEExpertRouter::route_token(const float* x, const float* W_r, size_t d_model) {
    MoERoutingDecision decision;
    if (num_experts_ == 0 || !x || !W_r || d_model == 0) {
        return decision;
    }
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
    std::vector<float> probs;
    compute_softmax(decision.raw_logits.data(), num_experts_, probs);

    // 3-4. Top-k selection & renormalization (Convention C4)
    select_and_renormalize_topk(probs, top_k_, decision);
    return decision;
}

MoERoutingDecision MoEExpertRouter::route_token_sigmoid(const float* x, const float* W_r, size_t d_model) {
    MoERoutingDecision decision;
    if (num_experts_ == 0 || !x || !W_r || d_model == 0) {
        return decision;
    }
    decision.raw_logits.resize(num_experts_);
    std::vector<float> sig_scores(num_experts_);

    for (uint32_t e = 0; e < num_experts_; ++e) {
        float sum = 0.0f;
        const float* row = W_r + (e * d_model);
        for (size_t c = 0; c < d_model; ++c) {
            sum += row[c] * x[c];
        }
        decision.raw_logits[e] = sum;
        sig_scores[e] = std::isfinite(sum) ? (1.0f / (1.0f + std::exp(-sum))) : 0.0f;
    }

    select_and_renormalize_topk(sig_scores, top_k_, decision);
    return decision;
}

std::vector<MoERoutingDecision> MoEExpertRouter::route_tokens(const float* gate_logits, size_t batch_size) {
    if (num_experts_ == 0 || !gate_logits || batch_size == 0) {
        return {};
    }
    std::vector<MoERoutingDecision> decisions(batch_size);
    std::vector<float> probs;

    for (size_t b = 0; b < batch_size; ++b) {
        const float* logits = gate_logits + (b * num_experts_);
        decisions[b].raw_logits.assign(logits, logits + num_experts_);
        compute_softmax(logits, num_experts_, probs);
        select_and_renormalize_topk(probs, top_k_, decisions[b]);
    }

    return decisions;
}

NexusStatus MoEExpertRouter::ensure_active_experts(uint32_t layer_idx, const std::vector<uint32_t>& active_expert_ids) {
    for (uint32_t expert_id : active_expert_ids) {
        if (expert_id >= num_experts_) {
            return NexusStatus::ERROR_INVALID_ARGUMENT;
        }
    }

    std::unordered_set<uint32_t> next_active(active_expert_ids.begin(), active_expert_ids.end());
    if (!tier_mgr_) {
        currently_active_experts_ = std::move(next_active);
        return NexusStatus::SUCCESS;
    }

    // Evict/deactivate stale experts no longer in the active working set
    for (uint32_t old_id : currently_active_experts_) {
        if (next_active.find(old_id) == next_active.end()) {
            std::string old_prefix = "layers." + std::to_string(layer_idx) + ".experts." + std::to_string(old_id);
            tier_mgr_->deactivate_parameter(old_prefix + ".gate_proj.weight");
            tier_mgr_->deactivate_parameter(old_prefix + ".up_proj.weight");
            tier_mgr_->deactivate_parameter(old_prefix + ".down_proj.weight");
        }
    }

    for (uint32_t expert_id : active_expert_ids) {
        std::string expert_prefix = "layers." + std::to_string(layer_idx) + ".experts." + std::to_string(expert_id);
        const char* suffixes[3] = {".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"};
        for (const char* sfx : suffixes) {
            std::string param_name = expert_prefix + sfx;
            if (!tier_mgr_->activate_parameter(param_name)) {
                return tier_mgr_->get_tensor_view(param_name)
                    ? NexusStatus::ERROR_OUT_OF_TIER0_MEMORY
                    : NexusStatus::ERROR_TENSOR_NOT_FOUND;
            }
        }
    }
    currently_active_experts_ = std::move(next_active);
    return NexusStatus::SUCCESS;
}

void MoEExpertRouter::prefetch_next_layer_experts(uint32_t next_layer_idx, const std::vector<uint32_t>& historical_experts) {
    if (!tier_mgr_) return;
    for (uint32_t expert_id : historical_experts) {
        std::string expert_prefix = "layers." + std::to_string(next_layer_idx) + ".experts." + std::to_string(expert_id);
        tier_mgr_->prefetch_parameter_async(expert_prefix + ".gate_proj.weight");
    }
}

// ============================================================================
// DeepSeekMoE (arXiv:2401.06066, manifest id 92, Bucket 4):
// Shared expert isolation + fine-grained top-K_r routed expert selection (Sec. 3.1-3.2).
// ============================================================================
DeepSeekMoERoutingDecision MoEExpertRouter::route_deepseek_moe(
    const float* x,
    const float* W_r,
    size_t d_model,
    const DeepSeekMoEConfig& cfg
) {
    DeepSeekMoERoutingDecision out;
    if (!cfg.enabled || !x || !W_r || d_model == 0 || cfg.num_routed_experts == 0) {
        return out;
    }

    // 1. Shared experts [0 .. num_shared_experts - 1] are always active with weight 1.0
    out.shared_expert_ids.resize(cfg.num_shared_experts);
    out.shared_weights.assign(cfg.num_shared_experts, 1.0f);
    for (uint32_t s = 0; s < cfg.num_shared_experts; ++s) {
        out.shared_expert_ids[s] = s;
    }

    // 2. Compute logits for routed experts [0 .. num_routed_experts - 1]
    out.routed.raw_logits.resize(cfg.num_routed_experts);
    for (uint32_t e = 0; e < cfg.num_routed_experts; ++e) {
        float dot = 0.0f;
        const float* row = W_r + static_cast<size_t>(e) * d_model;
        for (size_t j = 0; j < d_model; ++j) {
            dot += row[j] * x[j];
        }
        out.routed.raw_logits[e] = dot;
    }

    std::vector<float> probs;
    compute_softmax(out.routed.raw_logits.data(), cfg.num_routed_experts, probs);
    select_and_renormalize_topk(probs, cfg.top_k_routed, out.routed);

    // Offset routed expert IDs by num_shared_experts so global expert IDs are disjoint
    for (uint32_t& id : out.routed.selected_expert_ids) {
        id += cfg.num_shared_experts;
    }
    return out;
}

// ============================================================================
// Switch Transformers (arXiv:2101.03961, manifest id 93, Bucket 4):
// Top-1 routing (no renorm), capacity factor token dropping, and aux loss (Sec. 2.1, Eq. 4-6).
// ============================================================================
SwitchRoutingResult MoEExpertRouter::route_switch_batch(
    const float* gate_logits,
    size_t batch_size,
    const SwitchConfig& cfg
) {
    SwitchRoutingResult res;
    if (!cfg.enabled || !gate_logits || batch_size == 0 || num_experts_ == 0) {
        return res;
    }

    const uint32_t N = num_experts_;
    const float raw_cap = (static_cast<float>(batch_size) / static_cast<float>(N)) * cfg.capacity_factor;
    res.expert_capacity = std::max<uint32_t>(1, static_cast<uint32_t>(std::ceil(raw_cap)));

    res.expert_ids.resize(batch_size, 0);
    res.gate_weights.resize(batch_size, 0.0f);
    res.dropped.resize(batch_size, false);

    std::vector<uint32_t> expert_counts(N, 0);
    std::vector<float> mean_probs(N, 0.0f);
    std::vector<float> probs(N, 0.0f);

    for (size_t t = 0; t < batch_size; ++t) {
        compute_softmax(gate_logits + t * N, N, probs);

        uint32_t best_id = 0;
        float best_p = probs[0];
        for (uint32_t e = 0; e < N; ++e) {
            mean_probs[e] += probs[e];
            if (probs[e] > best_p) {
                best_p = probs[e];
                best_id = e;
            }
        }

        res.expert_ids[t] = best_id;
        if (expert_counts[best_id] < res.expert_capacity) {
            expert_counts[best_id]++;
            res.gate_weights[t] = best_p; // Raw softmax probability (no renorm)
            res.dropped[t] = false;
        } else {
            res.gate_weights[t] = 0.0f;
            res.dropped[t] = true;
        }
    }

    // Auxiliary load-balancing loss: L_aux = alpha * N * sum_i (f_i * P_i)
    float dot_fp = 0.0f;
    const float inv_T = 1.0f / static_cast<float>(batch_size);
    for (uint32_t e = 0; e < N; ++e) {
        const float f_i = static_cast<float>(expert_counts[e]) * inv_T;
        const float P_i = mean_probs[e] * inv_T;
        dot_fp += f_i * P_i;
    }
    res.aux_loss = cfg.aux_loss_alpha * static_cast<float>(N) * dot_fp;
    return res;
}

// ============================================================================
// Not All Experts are Equal (arXiv:2402.14800, manifest id 95, Bucket 4):
// Dynamic expert skipping when secondary routing weight < threshold * primary (Sec. 3).
// ============================================================================
MoERoutingDecision MoEExpertRouter::route_with_expert_skipping(
    const float* x,
    const float* W_r,
    size_t d_model,
    const ExpertSkippingConfig& cfg
) {
    if (!cfg.enabled) {
        return {};
    }
    MoERoutingDecision dec = route_token(x, W_r, d_model);
    if (dec.routing_weights.size() <= 1) {
        return dec;
    }
    const float w0 = dec.routing_weights[0];
    std::vector<uint32_t> kept_ids = {dec.selected_expert_ids[0]};
    std::vector<float> kept_w = {w0};
    for (size_t k = 1; k < dec.routing_weights.size(); ++k) {
        if (dec.routing_weights[k] >= cfg.skip_ratio_threshold * w0) {
            kept_ids.push_back(dec.selected_expert_ids[k]);
            kept_w.push_back(dec.routing_weights[k]);
        }
    }
    dec.selected_expert_ids = std::move(kept_ids);
    dec.routing_weights = std::move(kept_w);
    return dec;
}

// ============================================================================
// ExpertFlow (arXiv:2410.17954, manifest id 96, Bucket 4):
// Predictive expert caching and locality-aware token scheduling (Sec. 3).
// ============================================================================
std::vector<size_t> MoEExpertRouter::schedule_tokens_by_expert_locality(
    const std::vector<uint32_t>& token_primary_experts,
    const std::unordered_set<uint32_t>& cached_experts,
    const ExpertFlowConfig& cfg
) const {
    if (!cfg.enabled || token_primary_experts.empty()) {
        return {};
    }
    std::vector<size_t> cached_first;
    std::vector<size_t> uncached_later;
    cached_first.reserve(token_primary_experts.size());
    for (size_t i = 0; i < token_primary_experts.size(); ++i) {
        if (cached_experts.count(token_primary_experts[i]) > 0) {
            cached_first.push_back(i);
        } else {
            uncached_later.push_back(i);
        }
    }
    cached_first.insert(cached_first.end(), uncached_later.begin(), uncached_later.end());
    return cached_first;
}


// ============================================================================
// ASR MoE Dynamic Downsampling (arXiv:2606.10439, id 94, Bucket 4)
// ============================================================================
int asr_moe_downsample_factor(float router_confidence, const AsrDownsampleConfig& cfg) {
    if (!cfg.enabled) return 1;
    const float c = std::max(0.0f, std::min(1.0f, router_confidence));
    return std::max(1, std::min(cfg.max_factor, static_cast<int>(std::ceil(c * static_cast<float>(cfg.max_factor)))));
}


// ============================================================================
// Vision MoE Routing Balance (arXiv:2601.15021, id 97, Bucket 4)
// ============================================================================
float vision_moe_load_entropy(const std::vector<float>& expert_loads, const VisionMoeBalanceConfig& cfg) {
    if (!cfg.enabled || expert_loads.size() < 2) return -1.0f;
    double total = 0.0;
    for (float v : expert_loads) total += std::max(0.0f, v);
    if (total <= 0.0) return -1.0f;
    double h = 0.0;
    for (float v : expert_loads) {
        const double p = std::max(0.0f, v) / total;
        if (p > 0.0) h -= p * std::log(p);
    }
    return static_cast<float>(h / std::log(static_cast<double>(expert_loads.size())));
}


// ============================================================================
// GEM Graph-Enhanced MoE (arXiv:2605.04449, id 98, Bucket 4)
// ============================================================================
std::vector<float> gem_graph_smooth(
    const std::vector<float>& weights,
    const std::vector<std::vector<size_t>>& neighbors,
    const GemConfig& cfg
) {
    if (!cfg.enabled || weights.empty() || neighbors.size() != weights.size()) return weights;
    std::vector<float> out = weights;
    for (size_t i = 0; i < weights.size(); ++i) {
        if (neighbors[i].empty()) continue;
        double m = 0.0;
        size_t cnt = 0;
        for (size_t j : neighbors[i]) if (j < weights.size()) { m += weights[j]; ++cnt; }
        if (cnt == 0) continue;
        out[i] = (1.0f - cfg.alpha) * weights[i] + cfg.alpha * static_cast<float>(m / static_cast<double>(cnt));
    }
    return out;
}


// ============================================================================
// Task-Conditioned Routing Signatures (arXiv:2603.11114, id 99, Bucket 4)
// ============================================================================
std::vector<size_t> task_signature_topk(
    const std::vector<float>& task_signature,
    const std::vector<float>& expert_centroids,
    size_t dim,
    const TaskSignatureConfig& cfg
) {
    if (!cfg.enabled || dim == 0 || task_signature.size() != dim || expert_centroids.empty() ||
        expert_centroids.size() % dim != 0) return {};
    const size_t n_exp = expert_centroids.size() / dim;
    auto cosine = [&](size_t e) {
        double dot = 0.0, nt = 0.0, ne = 0.0;
        for (size_t d = 0; d < dim; ++d) {
            const double tv = task_signature[d], ev = expert_centroids[e * dim + d];
            dot += tv * ev; nt += tv * tv; ne += ev * ev;
        }
        if (nt <= 0.0 || ne <= 0.0) return -1.0;
        return dot / std::sqrt(nt * ne);
    };
    std::vector<size_t> idx(n_exp);
    for (size_t i = 0; i < n_exp; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return cosine(a) > cosine(b); });
    idx.resize(std::min(cfg.top_k, n_exp));
    return idx;
}


// ============================================================================
// Bayesian MoE Uncertainty (arXiv:2511.08968, id 100, Bucket 4)
// ============================================================================
float bayesian_moe_uncertainty(
    const std::vector<std::vector<float>>& expert_predictions,
    const BayesianMoeConfig& cfg
) {
    if (!cfg.enabled || expert_predictions.size() < 2) return -1.0f;
    const size_t dim = expert_predictions[0].size();
    if (dim == 0) return -1.0f;
    for (const auto& p : expert_predictions) if (p.size() != dim) return -1.0f;
    double total_var = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        double mean = 0.0;
        for (const auto& p : expert_predictions) mean += p[d];
        mean /= static_cast<double>(expert_predictions.size());
        double var = 0.0;
        for (const auto& p : expert_predictions) { const double diff = p[d] - mean; var += diff * diff; }
        total_var += var / static_cast<double>(expert_predictions.size());
    }
    return static_cast<float>(total_var / static_cast<double>(dim));
}


// ============================================================================
// Canonical Top-k MoE Routing (manifest id 101, Bucket 4)
// ============================================================================
std::vector<std::vector<size_t>> canonical_topk_route(
    const std::vector<float>& router_logits,
    size_t num_experts,
    const CanonicalTopkConfig& cfg
) {
    if (!cfg.enabled || num_experts == 0 || router_logits.empty() || router_logits.size() % num_experts != 0) return {};
    const size_t n_tok = router_logits.size() / num_experts;
    const size_t k = std::min(cfg.top_k, num_experts);
    std::vector<std::vector<size_t>> out;
    for (size_t t = 0; t < n_tok; ++t) {
        std::vector<size_t> idx(num_experts);
        for (size_t i = 0; i < num_experts; ++i) idx[i] = i;
        std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
            return router_logits[t * num_experts + a] > router_logits[t * num_experts + b];
        });
        idx.resize(k);
        out.push_back(idx);
    }
    return out;
}


// ============================================================================
// LEMoE Edit-Locality Routing (arXiv:2406.20030, id 102, Bucket 4)
// ============================================================================
std::vector<bool> lemoe_edit_mask(
    const std::vector<float>& edit_scope_scores,
    const LemoeConfig& cfg
) {
    if (!cfg.enabled) return std::vector<bool>(edit_scope_scores.size(), false);
    std::vector<bool> out(edit_scope_scores.size());
    for (size_t i = 0; i < edit_scope_scores.size(); ++i) out[i] = edit_scope_scores[i] >= cfg.edit_threshold;
    return out;
}


// ============================================================================
// EvoMoE Expert Evolution (arXiv:2505.23830, id 103, Bucket 4)
// ============================================================================
std::vector<bool> evomoe_active_mask(
    const std::vector<float>& expert_usages,
    const EvomoeConfig& cfg
) {
    if (!cfg.enabled || expert_usages.empty()) return std::vector<bool>(expert_usages.size(), true);
    double total = 0.0;
    size_t argmax = 0;
    for (size_t i = 0; i < expert_usages.size(); ++i) {
        total += std::max(0.0f, expert_usages[i]);
        if (expert_usages[i] > expert_usages[argmax]) argmax = i;
    }
    std::vector<bool> out(expert_usages.size(), true);
    if (total <= 0.0) return out;
    for (size_t i = 0; i < expert_usages.size(); ++i) {
        const double frac = std::max(0.0f, expert_usages[i]) / total;
        out[i] = (frac >= cfg.retire_threshold) || (i == argmax);
    }
    return out;
}


// ============================================================================
// Enterprise Retrieval Expert Selection (arXiv:2407.06718, id 104, Bucket 4)
// ============================================================================
int enterprise_select_expert(
    const std::vector<float>& retrieval_relevance,
    const EnterpriseExpertConfig& cfg
) {
    if (!cfg.enabled || retrieval_relevance.empty()) return -1;
    int best = 0;
    for (size_t i = 1; i < retrieval_relevance.size(); ++i)
        if (retrieval_relevance[i] > retrieval_relevance[static_cast<size_t>(best)]) best = static_cast<int>(i);
    if (retrieval_relevance[static_cast<size_t>(best)] < cfg.relevance_threshold) return cfg.fallback_expert;
    return best;
}


// ============================================================================
// WDMoE Expert Placement (arXiv:2405.03131, id 105, Bucket 4)
// ============================================================================
std::vector<size_t> wdmoe_place_experts(
    const std::vector<float>& latency_expert_node,
    size_t num_nodes,
    const WdmoePlaceConfig& cfg
) {
    if (!cfg.enabled || num_nodes == 0 || latency_expert_node.empty() ||
        latency_expert_node.size() % num_nodes != 0) return {};
    const size_t n_exp = latency_expert_node.size() / num_nodes;
    std::vector<size_t> out;
    for (size_t e = 0; e < n_exp; ++e) {
        size_t best = 0;
        for (size_t n = 1; n < num_nodes; ++n)
            if (latency_expert_node[e * num_nodes + n] < latency_expert_node[e * num_nodes + best]) best = n;
        out.push_back(best);
    }
    return out;
}


// ============================================================================
// WDMoE Latency-Aware Routing (arXiv:2411.06681, id 106, Bucket 4)
// ============================================================================
int wdmoe_select_expert(
    const std::vector<float>& router_scores,
    const std::vector<float>& expert_latencies,
    const WdmoeRouteConfig& cfg
) {
    if (!cfg.enabled || router_scores.empty() || router_scores.size() != expert_latencies.size()) return -1;
    float lmax = 0.0f;
    for (float l : expert_latencies) lmax = std::max(lmax, l);
    if (lmax <= 0.0f) lmax = 1.0f;
    int best = 0;
    float best_val = -1e30f;
    for (size_t i = 0; i < router_scores.size(); ++i) {
        const float v = router_scores[i] - cfg.latency_weight * (expert_latencies[i] / lmax);
        if (i == 0 || v > best_val) { best_val = v; best = static_cast<int>(i); }
    }
    return best;
}


// ============================================================================
// FactorLLM Knowledge Factorization (arXiv:2408.11855, id 107, Bucket 4)
// ============================================================================
std::vector<float> factorllm_combine(
    const std::vector<float>& factor_weights,
    const std::vector<float>& factor_vectors,
    size_t dim,
    const FactorLlmConfig& cfg
) {
    if (dim == 0) return {};
    std::vector<float> out(dim, 0.0f);
    if (!cfg.enabled) return out;
    if (factor_vectors.size() != factor_weights.size() * dim) return out;
    for (size_t f = 0; f < factor_weights.size(); ++f)
        for (size_t d = 0; d < dim; ++d)
            out[d] += factor_weights[f] * factor_vectors[f * dim + d];
    return out;
}


// ============================================================================
// SciDFM Domain-Conditioned Routing (arXiv:2409.18412, id 108, Bucket 4)
// ============================================================================
std::vector<bool> scidfm_domain_mask(size_t domain_id, size_t num_experts, const SciDfmConfig& cfg) {
    std::vector<bool> out(num_experts, true);
    if (!cfg.enabled) return out;
    for (size_t e = 0; e < num_experts; ++e) {
        const uint32_t h = static_cast<uint32_t>((e + 1) * 2654435761u + (domain_id + 1) * 40503u);
        out[e] = ((h >> 16) % 2u) == 0u;
    }
    bool any = false;
    for (bool v : out) any = any || v;
    if (!any && num_experts > 0) out[0] = true;  // never route to the empty set
    return out;
}


// ============================================================================
// MoELoRA Contrastive Selection (arXiv:2402.12851, id 109, Bucket 4)
// ============================================================================
int moelora_select_expert(
    const std::vector<float>& task_similarities,
    const MoeloraConfig& cfg
) {
    if (!cfg.enabled || task_similarities.size() < 2) return -1;
    double sum = 0.0;
    for (float s : task_similarities) sum += s;
    const double n = static_cast<double>(task_similarities.size());
    int best = -1;
    double best_margin = -1e30;
    for (size_t i = 0; i < task_similarities.size(); ++i) {
        const double others = (sum - task_similarities[i]) / (n - 1.0);
        const double margin = task_similarities[i] - others;
        if (margin > best_margin) { best_margin = margin; best = static_cast<int>(i); }
    }
    return best;
}


// ============================================================================
// Network MoE Congestion-Aware Routing (arXiv:2402.09756, id 110, Bucket 4)
// ============================================================================
int netmoe_select_expert(
    const std::vector<float>& router_scores,
    const std::vector<float>& expert_loads,
    const NetmoeConfig& cfg
) {
    if (!cfg.enabled || router_scores.empty() || router_scores.size() != expert_loads.size()) return -1;
    int best = 0;
    float best_val = -1e30f;
    for (size_t i = 0; i < router_scores.size(); ++i) {
        const float v = router_scores[i] / (1.0f + std::max(0.0f, expert_loads[i]));
        if (i == 0 || v > best_val) { best_val = v; best = static_cast<int>(i); }
    }
    return best;
}

} // namespace nexus
