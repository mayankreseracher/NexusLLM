// Switch Transformers (arXiv:2101.03961, manifest id 93, Bucket 4):
// Proving test for top-1 unrenormalized routing, capacity factor token dropping, and aux loss (Sec. 2.1).

#include "moe_router.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Switch Transformers (arXiv:2101.03961, id 93) Routing...\n";

    MoEExpertRouter router(/*num_experts=*/4, /*top_k=*/1);

    // 4 tokens, 4 experts. All tokens strongly prefer expert 2.
    std::vector<float> logits(4 * 4, 0.0f);
    for (size_t t = 0; t < 4; ++t) {
        logits[t * 4 + 2] = 2.0f;
    }

    // 1. Default-off check
    {
        auto off_res = router.route_switch_batch(logits.data(), 4);
        assert(off_res.expert_ids.empty());
    }

    // 2. Enabled with capacity_factor = 1.0 -> C = ceil((4/4)*1.0) = 1
    SwitchConfig cfg;
    cfg.enabled = true;
    cfg.capacity_factor = 1.0f;
    cfg.aux_loss_alpha = 0.01f;

    auto res = router.route_switch_batch(logits.data(), 4, cfg);
    assert(res.expert_capacity == 1);
    assert(res.expert_ids.size() == 4);

    // Token 0 is accepted with raw softmax prob (< 1.0); tokens 1..3 are dropped
    float expected_p2 = std::exp(2.0f) / (std::exp(2.0f) + 3.0f);
    assert(!res.dropped[0]);
    assert(std::fabs(res.gate_weights[0] - expected_p2) < 1e-5f);
    for (size_t t = 1; t < 4; ++t) {
        assert(res.dropped[t]);
        assert(res.gate_weights[t] == 0.0f);
    }

    // Aux loss: f_2 = 1/4, P_2 = expected_p2, others f_i = 0
    float expected_aux = 0.01f * 4.0f * (0.25f * expected_p2);
    assert(std::fabs(res.aux_loss - expected_aux) < 1e-5f);

    std::cout << "[PASS] Switch Transformers (arXiv:2101.03961, id 93) passed!\n";
    return 0;
}
