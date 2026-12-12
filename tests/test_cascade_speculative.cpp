// Faster Cascades via Speculative Decoding (arXiv:2405.19261, manifest id 84, Bucket 3):
// Proving test for speculative cascade deferral rule (Sec. 3).

#include "spec_attn.hpp"
#include <cassert>
#include <iostream>

using namespace nexus;

int main() {
    std::cout << "[Test] Cascade Speculative Decoding (arXiv:2405.19261, id 84)...\n";

    // 1. Default-off check
    {
        CascadeSpeculativeRouter off_router;
        assert(!off_router.accept_without_deferral(0.99f));
    }

    // 2. Enabled: >= 0.6 accepted without deferral, < 0.6 deferred
    CascadeSpeculativeConfig cfg;
    cfg.enabled = true;
    cfg.deferral_threshold = 0.6f;
    CascadeSpeculativeRouter router(cfg);

    assert(router.accept_without_deferral(0.85f));
    assert(!router.accept_without_deferral(0.40f));

    std::cout << "[PASS] Cascade Speculative Decoding (arXiv:2405.19261, id 84) passed!\n";
    return 0;
}
