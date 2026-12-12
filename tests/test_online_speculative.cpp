// Online Speculative Decoding (arXiv:2310.07177, manifest id 83, Bucket 3):
// Proving test for online KL-divergence distillation update of draft logits (Sec. 3).

#include "spec_attn.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Online Speculative Decoding (arXiv:2310.07177, id 83)...\n";

    std::vector<float> draft_logits = {2.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> target_probs = {0.1f, 0.7f, 0.1f, 0.1f};

    // 1. Default-off check
    {
        OnlineSpeculativeUpdater off_upd;
        auto copy = draft_logits;
        assert(off_upd.update_draft_logits(copy, target_probs) == 0.0f);
        assert(copy == draft_logits);
    }

    // 2. Enabled: repeated online updates monotonically reduce KL(target || draft)
    OnlineSpeculativeConfig cfg;
    cfg.enabled = true;
    cfg.lr = 0.5f;
    OnlineSpeculativeUpdater upd(cfg);

    float kl1 = upd.update_draft_logits(draft_logits, target_probs);
    float kl2 = upd.update_draft_logits(draft_logits, target_probs);
    float kl3 = upd.update_draft_logits(draft_logits, target_probs);
    std::cout << "  KL progression: " << kl1 << " -> " << kl2 << " -> " << kl3 << "\n";
    assert(kl2 < kl1 && kl3 < kl2);

    std::cout << "[PASS] Online Speculative Decoding (arXiv:2310.07177, id 83) passed!\n";
    return 0;
}
