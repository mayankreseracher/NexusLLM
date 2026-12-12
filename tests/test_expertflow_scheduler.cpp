// ExpertFlow (arXiv:2410.17954, manifest id 96, Bucket 4):
// Proving test for predictive expert caching and locality-aware token scheduling (Sec. 3).

#include "moe_router.hpp"
#include <cassert>
#include <iostream>
#include <unordered_set>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] ExpertFlow (arXiv:2410.17954, id 96) Token Scheduling...\n";

    MoEExpertRouter router(8, 2);
    std::vector<uint32_t> token_experts = {5, 1, 7, 2};
    std::unordered_set<uint32_t> cached = {1, 2};

    // 1. Default-off check
    {
        MoEExpertRouter::ExpertFlowConfig off_cfg;
        assert(router.schedule_tokens_by_expert_locality(token_experts, cached, off_cfg).empty());
    }

    // 2. Enabled: tokens 1 (exp 1) and 3 (exp 2) scheduled before 0 (exp 5) and 2 (exp 7)
    MoEExpertRouter::ExpertFlowConfig cfg;
    cfg.enabled = true;
    auto order = router.schedule_tokens_by_expert_locality(token_experts, cached, cfg);
    assert((order == std::vector<size_t>{1, 3, 0, 2}));

    std::cout << "[PASS] ExpertFlow (arXiv:2410.17954, id 96) passed!\n";
    return 0;
}
