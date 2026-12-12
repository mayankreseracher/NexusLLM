// EAGLE (arXiv:2401.15077, manifest id 71, Bucket 3):
// Proving test for feature-level autoregressive drafting ([f_t; e_{t+1}] fusion) and tree expansion (Sec. 3).

#include "spec_attn.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] EAGLE (arXiv:2401.15077, id 71) Draft Head...\n";

    // 1. Default-off check
    {
        EagleDraftHead disabled_head;
        assert(!disabled_head.config().enabled);
        auto tree = disabled_head.expand_draft_tree(
            std::vector<float>(64, 1.0f),
            0,
            [](const std::vector<float>&) { return std::vector<float>{1.0f, 0.0f}; },
            [](int32_t) { return std::vector<float>(64, 1.0f); }
        );
        assert(tree.empty());
    }

    // 2. Feature + embedding fusion sensitivity check
    EagleConfig cfg;
    cfg.enabled = true;
    cfg.hidden_dim = 8;
    cfg.tree_depth = 2;
    cfg.branch_factor = 2;
    EagleDraftHead head(cfg);

    std::vector<float> f_a(8, 1.0f);
    std::vector<float> f_b(8, -1.0f);
    std::vector<float> e_1(8, 0.5f);

    auto fused_a = head.fuse_feature_and_embedding(f_a, e_1);
    auto fused_b = head.fuse_feature_and_embedding(f_b, e_1);
    assert(fused_a.size() == 8 && fused_b.size() == 8);
    // Changing f_t while holding e_{t+1} constant must change the fused feature
    assert(std::fabs(fused_a[0] - fused_b[0]) > 1e-4f);

    // 3. Tree expansion topology & log-prob monotonicity
    auto logits_fn = [](const std::vector<float>& feat) {
        std::vector<float> logits(4, 0.0f);
        for (size_t i = 0; i < 4; ++i) {
            logits[i] = feat[i % feat.size()] * static_cast<float>(4 - i);
        }
        return logits;
    };
    auto embed_fn = [](int32_t tok) {
        return std::vector<float>(8, 0.25f * static_cast<float>(tok + 1));
    };

    auto tree = head.expand_draft_tree(f_a, /*root_token_id=*/1, logits_fn, embed_fn);
    // 1 root + 2 depth-1 + 4 depth-2 = 7 nodes
    assert(tree.size() == 7);
    assert(tree[0].parent_idx == -1 && tree[0].depth == 0);
    for (size_t i = 1; i < tree.size(); ++i) {
        assert(tree[i].parent_idx >= 0 && static_cast<size_t>(tree[i].parent_idx) < i);
        assert(tree[i].depth == tree[tree[i].parent_idx].depth + 1);
        assert(tree[i].log_prob <= tree[tree[i].parent_idx].log_prob + 1e-6f);
    }

    std::cout << "[PASS] EAGLE (arXiv:2401.15077, id 71) all assertions passed!\n";
    return 0;
}
