// PyramidInfer (arXiv:2405.12532, manifest id 38, Bucket 1):
// Proving test for layer-wise decaying Pivotal Context (PvC) KV compression (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] PyramidInfer (arXiv:2405.12532, id 38) Layer Decay...\n";

    std::vector<float> scores(64, 0.2f);
    scores[5] = 3.0f;

    // 1. Default-off check
    {
        PyramidInferConfig off_cfg;
        assert(pyramidinfer_layer_select(0, scores, off_cfg).empty());
    }

    // 2. Enabled: deeper layers retain strictly fewer tokens
    PyramidInferConfig cfg;
    cfg.enabled = true;
    cfg.decay_ratio = 0.7f;
    cfg.recent_window = 8;

    auto l0 = pyramidinfer_layer_select(0, scores, cfg);
    auto l2 = pyramidinfer_layer_select(2, scores, cfg);
    auto l5 = pyramidinfer_layer_select(5, scores, cfg);
    assert(l0.size() > l2.size());
    assert(l2.size() > l5.size());

    std::cout << "  Retained counts: L0=" << l0.size() << ", L2=" << l2.size() << ", L5=" << l5.size() << "\n";
    std::cout << "[PASS] PyramidInfer (arXiv:2405.12532, id 38) passed!\n";
    return 0;
}
