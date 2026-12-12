// Component-Aware Self-Speculative Decoding in Hybrid Language Models (arXiv:2605.01106, manifest id 77, Bucket 3):
// Proving test for skipping quadratic attention layers in hybrid draft pass (Sec. 3).

#include "spec_attn.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Hybrid Self-Speculative (arXiv:2605.01106, id 77)...\n";

    // Hybrid model: layers 0,2,4 are SSM (false), layers 1,3 are Attention (true)
    std::vector<bool> is_attn = {false, true, false, true, false};

    // 1. Default-off check
    {
        HybridSelfSpecConfig off_cfg;
        assert(hybrid_self_spec_draft_layers(is_attn, off_cfg).empty());
    }

    // 2. Enabled: draft pass retains only SSM layers {0, 2, 4}
    HybridSelfSpecConfig cfg;
    cfg.enabled = true;
    cfg.skip_attn_in_draft = true;
    auto draft_layers = hybrid_self_spec_draft_layers(is_attn, cfg);
    assert((draft_layers == std::vector<size_t>{0, 2, 4}));

    std::cout << "[PASS] Hybrid Self-Speculative (arXiv:2605.01106, id 77) passed!\n";
    return 0;
}
