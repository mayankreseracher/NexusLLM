// Test: HybridKV (arXiv:2604.05887, manifest id 17, Bucket 1)
#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

int main() {
    using namespace nexus;

    HybridKVConfig off_cfg;
    assert(!off_cfg.enabled);
    assert(hybridkv_select_tokens({1.0f, 2.0f}, {false, true}, off_cfg).empty());

    HybridKVConfig cfg;
    cfg.enabled = true;
    cfg.text_keep_ratio = 0.5f;   // 2 of 4 text tokens
    cfg.vision_keep_ratio = 0.25f;// 1 of 4 vision tokens

    std::vector<float> scores = {0.1f, 0.9f, 0.3f, 0.8f, 0.2f, 0.95f, 0.4f, 0.5f};
    std::vector<bool> is_vision = {false, false, false, false, true, true, true, true};

    auto kept = hybridkv_select_tokens(scores, is_vision, cfg);
    // Expected text: indices 1 (0.9), 3 (0.8); vision: index 5 (0.95)
    assert(kept.size() == 3);
    assert(kept[0] == 1 && kept[1] == 3 && kept[2] == 5);

    std::cout << "[PASS] HybridKV (arXiv:2604.05887, id 17) passed!\n";
    return 0;
}
