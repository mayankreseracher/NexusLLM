// Mixtral of Experts (arXiv:2401.04088, manifest id 91, Bucket 4):
// Proving test for 8-expert top-2 softmax routing and weight renormalization (Sec. 2.1).

#include "moe_router.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Mixtral of Experts (arXiv:2401.04088, id 91) Routing...\n";

    // Mixtral 8x7B configuration: 8 experts, top-2
    MoEExpertRouter router(/*num_experts=*/8, /*top_k=*/2);
    const size_t d_model = 4;
    std::vector<float> x = {1.0f, 0.5f, -0.5f, 0.25f};
    // W_r [8 x 4]: make expert 3 and expert 6 clearly highest
    std::vector<float> W_r(8 * d_model, 0.0f);
    // Expert 3 dot x = 2.0
    W_r[3 * d_model + 0] = 2.0f;
    // Expert 6 dot x = 1.0
    W_r[6 * d_model + 0] = 1.0f;
    // Expert 0 dot x = 0.2
    W_r[0 * d_model + 0] = 0.2f;

    auto dec = router.route_token(x.data(), W_r.data(), d_model);
    assert(dec.selected_expert_ids.size() == 2);
    assert(dec.routing_weights.size() == 2);
    assert(dec.selected_expert_ids[0] == 3);
    assert(dec.selected_expert_ids[1] == 6);

    // Renormalized weights must sum to 1.0
    float w_sum = dec.routing_weights[0] + dec.routing_weights[1];
    assert(std::fabs(w_sum - 1.0f) < 1e-5f);
    // Weight ratio must match exp(2.0) / (exp(2.0) + exp(1.0))
    float expected_w0 = std::exp(2.0f) / (std::exp(2.0f) + std::exp(1.0f));
    assert(std::fabs(dec.routing_weights[0] - expected_w0) < 1e-5f);

    std::cout << "[PASS] Mixtral of Experts (arXiv:2401.04088, id 91) passed!\n";
    return 0;
}
