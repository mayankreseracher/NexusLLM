// DeepSeekMoE (arXiv:2401.06066, manifest id 92, Bucket 4):
// Proving test for shared expert isolation + fine-grained top-K_r routed selection (Sec. 3.1-3.2).

#include "moe_router.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] DeepSeekMoE (arXiv:2401.06066, id 92) Routing...\n";

    MoEExpertRouter router(66, 6);
    const size_t d_model = 4;
    std::vector<float> x = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> W_r(8 * d_model, 0.0f);
    // Routed experts 1, 3, 5 have highest logits
    W_r[1 * d_model + 0] = 3.0f;
    W_r[3 * d_model + 0] = 2.0f;
    W_r[5 * d_model + 0] = 1.0f;

    // 1. Default-off check
    {
        auto off_dec = router.route_deepseek_moe(x.data(), W_r.data(), d_model);
        assert(off_dec.shared_expert_ids.empty());
        assert(off_dec.routed.selected_expert_ids.empty());
    }

    // 2. Enabled: 2 shared experts + 8 routed experts (top-3)
    DeepSeekMoEConfig cfg;
    cfg.enabled = true;
    cfg.num_shared_experts = 2;
    cfg.num_routed_experts = 8;
    cfg.top_k_routed = 3;

    auto dec = router.route_deepseek_moe(x.data(), W_r.data(), d_model, cfg);
    assert(dec.shared_expert_ids.size() == 2);
    assert(dec.shared_expert_ids[0] == 0 && dec.shared_expert_ids[1] == 1);
    assert(dec.shared_weights[0] == 1.0f && dec.shared_weights[1] == 1.0f);

    assert(dec.routed.selected_expert_ids.size() == 3);
    // Offset by num_shared_experts (2): 1+2=3, 3+2=5, 5+2=7
    assert(dec.routed.selected_expert_ids[0] == 3);
    assert(dec.routed.selected_expert_ids[1] == 5);
    assert(dec.routed.selected_expert_ids[2] == 7);

    float routed_sum = 0.0f;
    for (float w : dec.routed.routing_weights) routed_sum += w;
    assert(std::fabs(routed_sum - 1.0f) < 1e-5f);

    std::cout << "[PASS] DeepSeekMoE (arXiv:2401.06066, id 92) passed!\n";
    return 0;
}
