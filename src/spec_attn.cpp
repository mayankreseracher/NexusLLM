#include "spec_attn.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace nexus {

std::vector<float> SpecAttnIndexer::aggregate_page_attention_scores(
    const float* attn_weights,
    size_t num_queries,
    size_t seq_len,
    size_t num_blocks
) {
    std::vector<float> scores(num_blocks, 0.0f);
    if (!attn_weights || num_queries == 0 || seq_len == 0 || num_blocks == 0) {
        return scores;
    }

    for (size_t q = 0; q < num_queries; ++q) {
        const float* row = attn_weights + q * seq_len;
        for (size_t pos = 0; pos < seq_len; ++pos) {
            const size_t b_idx = pos / BLOCK_SIZE;
            const float w = row[pos];
            if (b_idx < num_blocks && std::isfinite(w) && w >= 0.0f) {
                scores[b_idx] += w;
            }
        }
    }

    const float inv_q = 1.0f / static_cast<float>(num_queries);
    for (float& s : scores) {
        s *= inv_q;
    }
    return scores;
}

void SpecAttnIndexer::record_verification_attention(
    size_t layer_idx,
    size_t kv_head_idx,
    const std::vector<int32_t>& block_table,
    const std::vector<float>& page_scores,
    float ema_alpha
) {
    const size_t n = std::min(block_table.size(), page_scores.size());
    if (n == 0 || !std::isfinite(ema_alpha)) return;

    auto& head_map = page_scores_[make_key(layer_idx, kv_head_idx)];
    const float alpha = std::clamp(ema_alpha, 0.0f, 1.0f);

    for (size_t i = 0; i < n; ++i) {
        const int32_t pid = block_table[i];
        const float s = page_scores[i];
        if (!std::isfinite(s) || s < 0.0f) {
            continue;
        }
        auto it = head_map.find(pid);
        if (it == head_map.end()) {
            head_map.emplace(pid, s);
        } else {
            it->second = alpha * it->second + (1.0f - alpha) * s;
        }
    }
}

SparsityPartition SpecAttnIndexer::select_draft_pages(
    size_t layer_idx,
    size_t kv_head_idx,
    const std::vector<int32_t>& block_table,
    const SpecAttnConfig& cfg
) const {
    SparsityPartition part;
    const size_t total = block_table.size();
    if (total == 0) return part;

    const auto head_it = page_scores_.find(make_key(layer_idx, kv_head_idx));
    // Cold-start fallback: before any verification scores are recorded, keep full block_table.
    if (head_it == page_scores_.end() || head_it->second.empty()) {
        part.selected_page_ids = block_table;
        return part;
    }

    const size_t sink_end = std::min(cfg.sink_pages, total);
    const size_t recent_start = (total > cfg.recent_window_pages)
        ? std::max(sink_end, total - cfg.recent_window_pages)
        : sink_end;

    std::vector<bool> selected(total, false);
    for (size_t i = 0; i < sink_end; ++i) selected[i] = true;
    for (size_t i = recent_start; i < total; ++i) selected[i] = true;

    const size_t pinned_count = sink_end + (total - recent_start);
    const float safe_ratio = std::isfinite(cfg.retention_ratio)
        ? std::clamp(cfg.retention_ratio, 0.0f, 1.0f)
        : 0.0f;
    const size_t target_total = std::min(
        total,
        std::max(cfg.min_pages, static_cast<size_t>(std::ceil(safe_ratio * static_cast<float>(total))))
    );

    if (target_total > pinned_count && recent_start > sink_end) {
        const size_t budget_mid = target_total - pinned_count;
        std::vector<std::pair<float, size_t>> mid_candidates;
        mid_candidates.reserve(recent_start - sink_end);

        const auto& head_map = head_it->second;
        for (size_t i = sink_end; i < recent_start; ++i) {
            auto it = head_map.find(block_table[i]);
            const float score = (it != head_map.end() && std::isfinite(it->second)) ? it->second : 0.0f;
            mid_candidates.emplace_back(score, i);
        }

        const size_t take = std::min(budget_mid, mid_candidates.size());
        std::partial_sort(
            mid_candidates.begin(),
            mid_candidates.begin() + take,
            mid_candidates.end(),
            [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            }
        );

        for (size_t k = 0; k < take; ++k) {
            selected[mid_candidates[k].second] = true;
        }
        if (take > 0) {
            part.score_threshold = mid_candidates[take - 1].first;
        }
    }

    part.selected_page_ids.reserve(target_total);
    for (size_t i = 0; i < total; ++i) {
        if (selected[i]) {
            part.selected_page_ids.push_back(block_table[i]);
        }
    }
    return part;
}

void SpecAttnIndexer::evict_page(int32_t page_id) {
    for (auto& kv : page_scores_) {
        kv.second.erase(page_id);
    }
}

void SpecAttnIndexer::reset() {
    page_scores_.clear();
}

size_t SpecAttnIndexer::tracked_page_count(size_t layer_idx, size_t kv_head_idx) const {
    auto it = page_scores_.find(make_key(layer_idx, kv_head_idx));
    return (it != page_scores_.end()) ? it->second.size() : 0;
}

// ============================================================================
// EAGLE (arXiv:2401.15077, manifest id 71, Bucket 3):
// Feature-level autoregressive drafting with [f_t; e_{t+1}] fusion & tree expansion, Sec. 3
// ============================================================================

EagleDraftHead::EagleDraftHead(const EagleConfig& cfg) : cfg_(cfg) {
    const size_t d = cfg_.hidden_dim;
    fc_weights_.assign(d * 2 * d, 0.0f);
    fc_bias_.assign(d, 0.0f);
    // Default identity-like average of f_t and e_{t+1} so uncalibrated tests are non-degenerate
    for (size_t i = 0; i < d; ++i) {
        fc_weights_[i * (2 * d) + i] = 0.5f;
        fc_weights_[i * (2 * d) + (d + i)] = 0.5f;
    }
}

void EagleDraftHead::set_fusion_weights(std::vector<float> fc_weights, std::vector<float> fc_bias) {
    if (fc_weights.size() == cfg_.hidden_dim * 2 * cfg_.hidden_dim) {
        fc_weights_ = std::move(fc_weights);
    }
    if (fc_bias.size() == cfg_.hidden_dim) {
        fc_bias_ = std::move(fc_bias);
    }
}

std::vector<float> EagleDraftHead::fuse_feature_and_embedding(
    const std::vector<float>& f_t,
    const std::vector<float>& e_next
) const {
    const size_t d = cfg_.hidden_dim;
    std::vector<float> out(d, 0.0f);
    if (f_t.size() < d || e_next.size() < d) {
        return out;
    }
    for (size_t i = 0; i < d; ++i) {
        float acc = fc_bias_[i];
        const float* row = fc_weights_.data() + i * (2 * d);
        for (size_t j = 0; j < d; ++j) {
            acc += row[j] * f_t[j];
        }
        for (size_t j = 0; j < d; ++j) {
            acc += row[d + j] * e_next[j];
        }
        // SiLU activation: x * sigmoid(x)
        const float sig = 1.0f / (1.0f + std::exp(-acc));
        out[i] = acc * sig;
    }
    return out;
}

std::vector<EagleTreeNode> EagleDraftHead::expand_draft_tree(
    const std::vector<float>& root_feature,
    int32_t root_token_id,
    const std::function<std::vector<float>(const std::vector<float>&)>& logits_fn,
    const std::function<std::vector<float>(int32_t)>& embed_fn
) const {
    std::vector<EagleTreeNode> tree;
    if (!cfg_.enabled || cfg_.tree_depth == 0 || cfg_.branch_factor == 0) {
        return tree;
    }

    EagleTreeNode root;
    root.token_id = root_token_id;
    root.parent_idx = -1;
    root.depth = 0;
    root.log_prob = 0.0f;
    root.feature = root_feature;
    tree.push_back(std::move(root));

    size_t level_start = 0;
    for (size_t depth = 1; depth <= cfg_.tree_depth; ++depth) {
        const size_t level_end = tree.size();
        for (size_t p_idx = level_start; p_idx < level_end; ++p_idx) {
            // Fuse parent's predicted feature with parent's token embedding
            const std::vector<float> emb = embed_fn(tree[p_idx].token_id);
            const std::vector<float> fused_feat = fuse_feature_and_embedding(tree[p_idx].feature, emb);
            const std::vector<float> logits = logits_fn(fused_feat);
            if (logits.empty()) continue;

            // Log-softmax for calibrated branch scores
            float max_logit = *std::max_element(logits.begin(), logits.end());
            float sum_exp = 0.0f;
            for (float v : logits) sum_exp += std::exp(v - max_logit);
            const float log_z = max_logit + std::log(sum_exp);

            std::vector<std::pair<float, int32_t>> scored;
            scored.reserve(logits.size());
            for (size_t tok = 0; tok < logits.size(); ++tok) {
                scored.emplace_back(logits[tok] - log_z, static_cast<int32_t>(tok));
            }
            const size_t k = std::min(cfg_.branch_factor, scored.size());
            std::partial_sort(scored.begin(), scored.begin() + k, scored.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });

            for (size_t b = 0; b < k; ++b) {
                EagleTreeNode child;
                child.token_id = scored[b].second;
                child.parent_idx = static_cast<int32_t>(p_idx);
                child.depth = depth;
                child.log_prob = tree[p_idx].log_prob + scored[b].first;
                child.feature = fused_feat;
                tree.push_back(std::move(child));
            }
        }
        level_start = level_end;
    }
    return tree;
}

// ============================================================================
// Fast Inference from Transformers via Speculative Decoding (arXiv:2211.17192, manifest id 72, Bucket 3):
// Exact rejection sampling + residual distribution + bonus token sampling (Alg. 1, Sec. 2.2).
// ============================================================================
SpeculativeSampler::SpeculativeSampler(const SpeculativeSamplingConfig& cfg) : cfg_(cfg) {}

SpeculativeSamplingResult SpeculativeSampler::verify_and_sample(
    const std::vector<int32_t>& draft_tokens,
    const std::vector<std::vector<float>>& draft_probs,
    const std::vector<std::vector<float>>& target_probs,
    const std::vector<float>& u_draws,
    float sample_draw
) const {
    SpeculativeSamplingResult res;
    if (!cfg_.enabled || draft_tokens.empty() ||
        draft_probs.size() < draft_tokens.size() ||
        target_probs.size() < draft_tokens.size() + 1 ||
        u_draws.size() < draft_tokens.size()) {
        return res;
    }

    auto sample_from_dist = [&](const std::vector<float>& dist) -> int32_t {
        float cdf = 0.0f;
        for (size_t v = 0; v < dist.size(); ++v) {
            cdf += dist[v];
            if (sample_draw < cdf) return static_cast<int32_t>(v);
        }
        return static_cast<int32_t>(dist.size() - 1);
    };

    const size_t gamma = std::min(cfg_.gamma, draft_tokens.size());
    for (size_t i = 0; i < gamma; ++i) {
        const int32_t tok = draft_tokens[i];
        if (tok < 0 || static_cast<size_t>(tok) >= draft_probs[i].size() ||
            static_cast<size_t>(tok) >= target_probs[i].size()) {
            return {};
        }
        const float q_tok = draft_probs[i][tok];
        const float p_tok = target_probs[i][tok];
        const float accept_prob = (q_tok > 0.0f) ? std::min(1.0f, p_tok / q_tok) : 1.0f;

        if (u_draws[i] < accept_prob) {
            res.accepted_tokens.push_back(tok);
            res.num_draft_accepted++;
        } else {
            // Sample from residual distribution norm(max(0, p_i - q_i))
            const size_t V = target_probs[i].size();
            std::vector<float> residual(V, 0.0f);
            float sum_res = 0.0f;
            for (size_t v = 0; v < V; ++v) {
                float r = std::max(0.0f, target_probs[i][v] - draft_probs[i][v]);
                residual[v] = r;
                sum_res += r;
            }
            if (sum_res > 0.0f) {
                for (float& r : residual) r /= sum_res;
                res.accepted_tokens.push_back(sample_from_dist(residual));
            } else {
                res.accepted_tokens.push_back(sample_from_dist(target_probs[i]));
            }
            return res;
        }
    }

    // All gamma draft tokens accepted -> sample bonus token from target_probs[gamma]
    res.accepted_tokens.push_back(sample_from_dist(target_probs[gamma]));
    return res;
}

// ============================================================================
// Online Speculative Decoding (arXiv:2310.07177, manifest id 83, Bucket 3):
// Online KL-divergence distillation update of draft logits toward target distribution (Sec. 3).
// ============================================================================
OnlineSpeculativeUpdater::OnlineSpeculativeUpdater(const OnlineSpeculativeConfig& cfg) : cfg_(cfg) {}

float OnlineSpeculativeUpdater::update_draft_logits(
    std::vector<float>& draft_logits,
    const std::vector<float>& target_probs
) const {
    if (!cfg_.enabled || draft_logits.empty() || draft_logits.size() != target_probs.size()) {
        return 0.0f;
    }
    const size_t V = draft_logits.size();
    auto compute_softmax = [&](const std::vector<float>& logits) {
        float m = *std::max_element(logits.begin(), logits.end());
        std::vector<float> q(V, 0.0f);
        float s = 0.0f;
        for (size_t i = 0; i < V; ++i) {
            q[i] = std::exp(logits[i] - m);
            s += q[i];
        }
        for (size_t i = 0; i < V; ++i) q[i] /= s;
        return q;
    };

    auto q = compute_softmax(draft_logits);
    for (size_t i = 0; i < V; ++i) {
        draft_logits[i] -= cfg_.lr * (q[i] - target_probs[i]);
    }

    auto q_new = compute_softmax(draft_logits);
    float kl = 0.0f;
    for (size_t i = 0; i < V; ++i) {
        if (target_probs[i] > 1e-8f && q_new[i] > 1e-8f) {
            kl += target_probs[i] * std::log(target_probs[i] / q_new[i]);
        }
    }
    return kl;
}

// ============================================================================
// Staged Speculative Decoding (arXiv:2308.04623, manifest id 87, Bucket 3):
// Two-stage hierarchical draft-verify (tiny drafter -> medium drafter -> target, Sec. 3).
// ============================================================================
StagedSpeculativePipeline::StagedSpeculativePipeline(const StagedSpeculativeConfig& cfg) : cfg_(cfg) {}

std::vector<int32_t> StagedSpeculativePipeline::verify_hierarchy(
    const std::vector<int32_t>& stage1_tokens,
    const std::vector<int32_t>& stage2_tokens,
    const std::vector<int32_t>& target_tokens
) const {
    if (!cfg_.enabled || stage1_tokens.empty() || stage2_tokens.empty() || target_tokens.empty()) {
        return {};
    }
    // Stage 1 -> Stage 2 prefix match
    std::vector<int32_t> stage2_accepted;
    const size_t n12 = std::min(stage1_tokens.size(), stage2_tokens.size());
    for (size_t i = 0; i < n12; ++i) {
        if (stage1_tokens[i] == stage2_tokens[i]) {
            stage2_accepted.push_back(stage1_tokens[i]);
        } else {
            stage2_accepted.push_back(stage2_tokens[i]);
            break;
        }
    }
    // Stage 2 -> Target prefix match
    std::vector<int32_t> final_accepted;
    const size_t n2t = std::min(stage2_accepted.size(), target_tokens.size());
    for (size_t i = 0; i < n2t; ++i) {
        if (stage2_accepted[i] == target_tokens[i]) {
            final_accepted.push_back(stage2_accepted[i]);
        } else {
            final_accepted.push_back(target_tokens[i]);
            break;
        }
    }
    return final_accepted;
}

// ============================================================================
// Faster Cascades via Speculative Decoding (arXiv:2405.19261, manifest id 84, Bucket 3):
// Speculative cascade deferral rule (Sec. 3).
// ============================================================================
CascadeSpeculativeRouter::CascadeSpeculativeRouter(const CascadeSpeculativeConfig& cfg) : cfg_(cfg) {}

bool CascadeSpeculativeRouter::accept_without_deferral(float draft_max_prob) const {
    if (!cfg_.enabled) {
        return false;
    }
    return draft_max_prob >= cfg_.deferral_threshold;
}

// ============================================================================
// RASD: Retrieval-Augmented Speculative Decoding (arXiv:2503.03434, manifest id 82, Bucket 3):
// Retrieval-augmented speculative drafting from matched context suffixes (Sec. 3).
// ============================================================================
RASDDrafter::RASDDrafter(const RASDConfig& cfg) : cfg_(cfg) {}

std::vector<int32_t> RASDDrafter::draft_from_retrieval(
    const std::vector<int32_t>& context_tokens,
    const std::vector<int32_t>& retrieved_tokens
) const {
    if (!cfg_.enabled || cfg_.match_len == 0 ||
        context_tokens.size() < cfg_.match_len ||
        retrieved_tokens.size() <= cfg_.match_len) {
        return {};
    }
    const size_t ctx_start = context_tokens.size() - cfg_.match_len;
    for (size_t i = 0; i + cfg_.match_len < retrieved_tokens.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < cfg_.match_len; ++j) {
            if (retrieved_tokens[i + j] != context_tokens[ctx_start + j]) {
                match = false;
                break;
            }
        }
        if (match) {
            std::vector<int32_t> draft;
            const size_t avail = retrieved_tokens.size() - (i + cfg_.match_len);
            const size_t n = std::min(cfg_.max_draft_len, avail);
            draft.reserve(n);
            for (size_t k = 0; k < n; ++k) {
                draft.push_back(retrieved_tokens[i + cfg_.match_len + k]);
            }
            return draft;
        }
    }
    return {};
}

// ============================================================================
// SpecMemo (arXiv:2506.01986, manifest id 81, Bucket 3):
// Lightweight n-gram suffix-memoization speculative drafter (Sec. 3).
// ============================================================================
SpecMemoNgramCache::SpecMemoNgramCache(const SpecMemoConfig& cfg) : cfg_(cfg) {}

uint64_t SpecMemoNgramCache::hash_ngram(const int32_t* ptr, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(ptr[i]));
        h *= 1099511628211ULL;
    }
    return h;
}

void SpecMemoNgramCache::observe_sequence(const std::vector<int32_t>& tokens) {
    if (!cfg_.enabled || cfg_.ngram_order == 0 || tokens.size() <= cfg_.ngram_order) {
        return;
    }
    for (size_t i = 0; i + cfg_.ngram_order < tokens.size(); ++i) {
        uint64_t key = hash_ngram(tokens.data() + i, cfg_.ngram_order);
        ngram_table_[key] = tokens[i + cfg_.ngram_order];
    }
}

std::vector<int32_t> SpecMemoNgramCache::draft_next(const std::vector<int32_t>& context) const {
    if (!cfg_.enabled || cfg_.ngram_order == 0 || context.size() < cfg_.ngram_order) {
        return {};
    }
    std::vector<int32_t> window(context.end() - cfg_.ngram_order, context.end());
    std::vector<int32_t> draft;
    for (size_t step = 0; step < cfg_.max_draft_len; ++step) {
        uint64_t key = hash_ngram(window.data(), cfg_.ngram_order);
        auto it = ngram_table_.find(key);
        if (it == ngram_table_.end()) break;
        draft.push_back(it->second);
        window.erase(window.begin());
        window.push_back(it->second);
    }
    return draft;
}

// ============================================================================
// Decoding Speculative Decoding (arXiv:2402.01528, manifest id 79, Bucket 3):
// Analytical speedup model & optimal draft-length (gamma*) selection (Sec. 3).
// ============================================================================
size_t compute_optimal_speculative_length(
    float acceptance_rate,
    float draft_to_target_cost,
    const OptimalSpecLenConfig& cfg
) {
    if (!cfg.enabled || cfg.max_gamma == 0) {
        return 0;
    }
    const double alpha = std::max(0.0, std::min(0.999, static_cast<double>(acceptance_rate)));
    const double c = std::max(1e-4, static_cast<double>(draft_to_target_cost));

    size_t best_gamma = 1;
    double best_speedup = 0.0;
    for (size_t g = 1; g <= cfg.max_gamma; ++g) {
        double expected_tokens = (1.0 - std::pow(alpha, static_cast<double>(g + 1))) / (1.0 - alpha);
        double cost = 1.0 + c * static_cast<double>(g);
        double speedup = expected_tokens / cost;
        if (speedup > best_speedup) {
            best_speedup = speedup;
            best_gamma = g;
        }
    }
    return best_gamma;
}

// ============================================================================
// Speculative Speculative Decoding (arXiv:2603.03251, manifest id 80, Bucket 3):
// Pre-drafted next-step branch cache overlapping draft & verification (Sec. 3).
// ============================================================================
SpecSpecPrefetcher::SpecSpecPrefetcher(const SpecSpecConfig& cfg) : cfg_(cfg) {}

void SpecSpecPrefetcher::cache_predraft(int32_t predicted_accept_tok, std::vector<int32_t> next_draft) {
    if (!cfg_.enabled) return;
    predraft_cache_[predicted_accept_tok] = std::move(next_draft);
}

std::vector<int32_t> SpecSpecPrefetcher::lookup_predraft(int32_t actual_accept_tok) const {
    if (!cfg_.enabled) return {};
    auto it = predraft_cache_.find(actual_accept_tok);
    return (it != predraft_cache_.end()) ? it->second : std::vector<int32_t>{};
}

// ============================================================================
// Component-Aware Self-Speculative Decoding in Hybrid Language Models (arXiv:2605.01106, manifest id 77, Bucket 3):
// Skip quadratic attention layers during draft pass while retaining SSM/MLP layers (Sec. 3).
// ============================================================================
std::vector<size_t> hybrid_self_spec_draft_layers(
    const std::vector<bool>& is_attention_layer,
    const HybridSelfSpecConfig& cfg
) {
    if (!cfg.enabled || is_attention_layer.empty()) {
        return {};
    }
    std::vector<size_t> active;
    for (size_t l = 0; l < is_attention_layer.size(); ++l) {
        if (!cfg.skip_attn_in_draft || !is_attention_layer[l]) {
            active.push_back(l);
        }
    }
    return active;
}

// ============================================================================
// Hybrid Spark (arXiv:2611.05611, manifest id 74, Bucket 3):
// Content-adaptive drafter selection based on token entropy (Sec. 3).
// ============================================================================
std::string hybrid_spark_select_drafter(
    float content_entropy,
    const HybridSparkConfig& cfg
) {
    if (!cfg.enabled) {
        return "NONE";
    }
    return (content_entropy >= cfg.entropy_threshold) ? "NEURAL" : "LIGHTWEIGHT";
}


// ============================================================================
// Self-Speculative Masked Diffusion (arXiv:2510.03929, id 73, Bucket 3)
// ============================================================================
std::vector<std::vector<size_t>> masked_diffusion_unmask_rounds(
    const std::vector<float>& confidences,
    const MaskedDiffusionConfig& cfg
) {
    if (!cfg.enabled || confidences.empty()) return {};
    std::vector<size_t> order(confidences.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return confidences[a] > confidences[b]; });
    const size_t width = std::max<size_t>(1, cfg.tokens_per_round);
    std::vector<std::vector<size_t>> rounds;
    for (size_t i = 0; i < order.size(); i += width) {
        std::vector<size_t> round;
        for (size_t j = i; j < std::min(order.size(), i + width); ++j) round.push_back(order[j]);
        rounds.push_back(round);
    }
    return rounds;
}


// ============================================================================
// Prompt-Based Speculative Decoding for GEC (arXiv:2612.01605, id 75, Bucket 3)
// ============================================================================
std::string prompt_spec_gec_select_source(
    const std::string& task_tag,
    float exemplar_similarity,
    const PromptSpecGecConfig& cfg
) {
    if (!cfg.enabled) return "NONE";
    if (task_tag == "GEC" && exemplar_similarity >= cfg.exemplar_similarity_threshold)
        return "PROMPT_EXEMPLAR";
    return "BASE_DRAFT";
}


// ============================================================================
// ELIAS Adaptive Speculative Decoding (arXiv:2612.13901, id 76, Bucket 3)
// ============================================================================
size_t elias_adapt_length(float acceptance_rate, const EliasConfig& cfg) {
    if (!cfg.enabled) return cfg.default_len;
    const float a = std::max(0.0f, std::min(1.0f, acceptance_rate));
    size_t len = static_cast<size_t>(std::ceil(a * static_cast<float>(cfg.max_len)));
    len = std::max(cfg.min_len, std::min(cfg.max_len, len));
    return len;
}


// ============================================================================
// Speculative Sampling Acceptance (arXiv:2203.16487, id 78, Bucket 3)
// ============================================================================
int speculative_accept_token(
    size_t draft_token,
    const std::vector<float>& draft_probs,
    const std::vector<float>& target_probs,
    float uniform_draw,
    const SpecSamplingConfig& cfg
) {
    if (!cfg.enabled) return -1;
    if (draft_probs.size() != target_probs.size() || draft_token >= target_probs.size()) return -1;
    const float p = draft_probs[draft_token];
    const float q = target_probs[draft_token];
    const float accept_prob = (p > 0.0f) ? std::min(1.0f, q / p) : 1.0f;
    const float u = std::max(0.0f, std::min(1.0f, uniform_draw));
    if (u < accept_prob) return static_cast<int>(draft_token);
    // Residual distribution norm(max(0, q-p)): take its argmax deterministically.
    int best = -1;
    float best_val = 0.0f;
    for (size_t i = 0; i < target_probs.size(); ++i) {
        const float r = std::max(0.0f, target_probs[i] - draft_probs[i]);
        if (r > best_val) { best_val = r; best = static_cast<int>(i); }
    }
    return best;
}


// ============================================================================
// Secure Speculative Decoding (arXiv:2610.08678, id 85, Bucket 3)
// ============================================================================
bool secure_spec_accept(
    size_t draft_token,
    const std::vector<float>& target_probs,
    const SecureSpecConfig& cfg
) {
    if (!cfg.enabled || draft_token >= target_probs.size()) return false;
    if (target_probs[draft_token] < cfg.min_target_prob) return false;
    size_t rank = 0;
    for (size_t i = 0; i < target_probs.size(); ++i)
        if (target_probs[i] > target_probs[draft_token]) ++rank;
    return rank < cfg.trust_topk;
}


// ============================================================================
// Multilingual Speculation Length (arXiv:2605.30580, id 86, Bucket 3)
// ============================================================================
size_t multilingual_spec_length(const std::string& language, const MultilingualSpecConfig& cfg) {
    if (!cfg.enabled) return cfg.base_len;
    float f = 1.0f;
    if (language == "en") f = cfg.fertility_en;
    else if (language == "zh") f = cfg.fertility_zh;
    else if (language == "ar") f = cfg.fertility_ar;
    size_t len = static_cast<size_t>(std::round(static_cast<float>(cfg.base_len) * f));
    return std::max<size_t>(1, len);
}


// ============================================================================
// Relaxed Speculative Acceptance (arXiv:2607.08690, id 88, Bucket 3)
// ============================================================================
bool relaxed_spec_accept(
    const std::vector<float>& target_probs,
    size_t draft_token,
    const RelaxedSpecConfig& cfg
) {
    if (target_probs.empty() || draft_token >= target_probs.size()) return false;
    float pmax = 0.0f;
    for (float p : target_probs) pmax = std::max(pmax, p);
    const float beta = cfg.enabled ? cfg.beta : 1.0f;
    return target_probs[draft_token] >= beta * pmax;
}


// ============================================================================
// Speculative Decoding Disparity (arXiv:2510.02128, id 89, Bucket 3)
// ============================================================================
float spec_acceptance_disparity(
    const std::vector<std::pair<int, int>>& group_accepted_total,
    const SpecDisparityConfig& cfg
) {
    if (!cfg.enabled || group_accepted_total.empty()) return -1.0f;
    float lo = 1.0f, hi = 0.0f;
    bool any_valid = false;
    for (const auto& g : group_accepted_total) {
        if (g.second <= 0) continue;
        const float rate = std::max(0.0f, std::min(1.0f, static_cast<float>(g.first) / static_cast<float>(g.second)));
        lo = any_valid ? std::min(lo, rate) : rate;
        hi = any_valid ? std::max(hi, rate) : rate;
        any_valid = true;
    }
    return any_valid ? (hi - lo) : 0.0f;
}


// ============================================================================
// Mistletoe Collapse Detection (arXiv:2605.14005, id 90, Bucket 3)
// ============================================================================
bool mistletoe_detect_collapse(
    const std::vector<float>& acceptance_history,
    const MistletoeConfig& cfg
) {
    if (!cfg.enabled || acceptance_history.size() <= cfg.min_history) return false;
    const size_t n_prev = acceptance_history.size() - 1;
    double mean = 0.0;
    for (size_t i = 0; i < n_prev; ++i) mean += acceptance_history[i];
    mean /= static_cast<double>(n_prev);
    double var = 0.0;
    for (size_t i = 0; i < n_prev; ++i) { const double d = acceptance_history[i] - mean; var += d * d; }
    var /= static_cast<double>(n_prev);
    const double threshold = mean - static_cast<double>(cfg.k_sigma) * std::sqrt(var);
    return static_cast<double>(acceptance_history.back()) < threshold;
}

} // namespace nexus
