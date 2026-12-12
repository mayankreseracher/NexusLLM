// Not All Experts are Equal (arXiv:2402.14800, manifest id 95, Bucket 4):
// Proving test for dynamic expert skipping when secondary weight < threshold * primary (Sec. 3).

#include "moe_router.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Expert Skipping (arXiv:2402.14800, id 95)...\n";

    MoEExpertRouter router(/*num_experts=*/4, /*top_k=*/2);
    const size_t d_model = 4;
    std::vector<float> x = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> W_r(4 * d_model, 0.0f);
    // Expert 0 dominant (logit=5.0), Expert 1 weak (logit=0.5)
    W_r[0 * d_model + 0] = 5.0f;
    W_r[1 * d_model + 0] = 0.5f;

    // 1. Default-off check
    {
        MoEExpertRouter::ExpertSkippingConfig off_cfg;
        assert(router.route_with_expert_skipping(x.data(), W_r.data(), d_model, off_cfg).selected_expert_ids.empty());
    }

    // 2. Enabled: weak secondary expert is skipped
    MoEExpertRouter::ExpertSkippingConfig cfg;
    cfg.enabled = true;
    cfg.skip_ratio_threshold = 0.3f;
    auto dec_skip = router.route_with_expert_skipping(x.data(), W_r.data(), d_model, cfg);
    assert(dec_skip.selected_expert_ids.size() == 1);
    assert(dec_skip.selected_expert_ids[0] == 0);

    // 3. Comparable secondary expert (logit=4.8) is retained
    W_r[1 * d_model + 0] = 4.8f;
    auto dec_keep = router.route_with_expert_skipping(x.data(), W_r.data(), d_model, cfg);
    assert(dec_keep.selected_expert_ids.size() == 2);

    std::cout << "[PASS] Expert Skipping (arXiv:2402.14800, id 95) passed!\n";
    return 0;
}
