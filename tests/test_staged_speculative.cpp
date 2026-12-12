// Accelerating LLM Inference with Staged Speculative Decoding (arXiv:2308.04623, manifest id 87, Bucket 3):
// Proving test for two-stage hierarchical draft-verify (Sec. 3).

#include "spec_attn.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Staged Speculative Decoding (arXiv:2308.04623, id 87)...\n";

    std::vector<int32_t> s1 = {10, 20, 30, 40};
    std::vector<int32_t> s2 = {10, 20, 99, 40};
    std::vector<int32_t> tgt = {10, 20, 99, 55};

    // 1. Default-off check
    {
        StagedSpeculativePipeline off_pipe;
        assert(off_pipe.verify_hierarchy(s1, s2, tgt).empty());
    }

    // 2. Enabled: Stage 1->2 accepts {10, 20, 99}; Stage 2->Target accepts {10, 20, 99}
    StagedSpeculativeConfig cfg;
    cfg.enabled = true;
    StagedSpeculativePipeline pipe(cfg);
    auto out = pipe.verify_hierarchy(s1, s2, tgt);
    assert((out == std::vector<int32_t>{10, 20, 99}));

    std::cout << "[PASS] Staged Speculative Decoding (arXiv:2308.04623, id 87) passed!\n";
    return 0;
}
