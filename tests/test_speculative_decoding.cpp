// Fast Inference from Transformers via Speculative Decoding (arXiv:2211.17192, manifest id 72, Bucket 3):
// Proving test for exact rejection sampling, residual resampling, and bonus token emission (Alg. 1, Sec. 2.2).

#include "spec_attn.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Speculative Decoding (arXiv:2211.17192, id 72)...\n";

    std::vector<int32_t> draft_tokens = {0, 1};
    std::vector<std::vector<float>> q = {
        {0.8f, 0.2f},
        {0.2f, 0.8f}
    };
    std::vector<std::vector<float>> p = {
        {0.8f, 0.2f},
        {0.9f, 0.1f}, // token 1 has p=0.1 < q=0.8 -> accept_prob = 0.125
        {0.3f, 0.7f}  // bonus distribution
    };

    // 1. Default-off check
    {
        SpeculativeSampler off_sampler;
        auto res = off_sampler.verify_and_sample(draft_tokens, q, p, {0.1f, 0.1f}, 0.5f);
        assert(res.accepted_tokens.empty());
    }

    SpeculativeSamplingConfig cfg;
    cfg.enabled = true;
    cfg.gamma = 2;
    SpeculativeSampler sampler(cfg);

    // 2. All accepted -> 2 draft tokens + 1 bonus token
    {
        auto res = sampler.verify_and_sample(draft_tokens, q, p, {0.5f, 0.05f}, 0.5f);
        assert(res.num_draft_accepted == 2);
        assert(res.accepted_tokens.size() == 3);
        assert(res.accepted_tokens[0] == 0);
        assert(res.accepted_tokens[1] == 1);
        assert(res.accepted_tokens[2] == 1); // bonus from {0.3, 0.7} at u=0.5
    }

    // 3. Rejection at index 1 (u=0.5 >= 0.125) -> residual max(0, p - q) = {0.7, 0.0} -> token 0
    {
        auto res = sampler.verify_and_sample(draft_tokens, q, p, {0.5f, 0.5f}, 0.5f);
        assert(res.num_draft_accepted == 1);
        assert(res.accepted_tokens.size() == 2);
        assert(res.accepted_tokens[0] == 0);
        assert(res.accepted_tokens[1] == 0);
    }

    std::cout << "[PASS] Speculative Decoding (arXiv:2211.17192, id 72) passed!\n";
    return 0;
}
