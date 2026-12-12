// Behavior-Preserving KV Cache Compression (arXiv:2610.06479, manifest id 5, Bucket 1):
// Proving test for KL-bounded KV eviction (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Behavior-Preserving KV (arXiv:2610.06479, id 5)...\n";

    std::vector<float> probs = {0.01f, 0.96f, 0.01f, 0.02f};

    // 1. Default-off check
    {
        BehaviorPreservingKVConfig off_cfg;
        assert(behavior_preserving_prune(probs, off_cfg).empty());
    }

    // 2. Enabled: kl_tolerance=0.05 -> -log(0.96) = 0.0408 <= 0.05 -> keeps only token 1
    BehaviorPreservingKVConfig cfg;
    cfg.enabled = true;
    cfg.kl_tolerance = 0.05f;
    auto kept = behavior_preserving_prune(probs, cfg);
    assert((kept == std::vector<size_t>{1}));

    std::cout << "[PASS] Behavior-Preserving KV (arXiv:2610.06479, id 5) passed!\n";
    return 0;
}
