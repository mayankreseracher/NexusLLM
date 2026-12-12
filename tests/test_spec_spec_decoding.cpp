// Speculative Speculative Decoding (arXiv:2603.03251, manifest id 80, Bucket 3):
// Proving test for pre-drafted next-step branch cache (Sec. 3).

#include "spec_attn.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Speculative Speculative Decoding (arXiv:2603.03251, id 80)...\n";

    // 1. Default-off check
    {
        SpecSpecPrefetcher off_pf;
        off_pf.cache_predraft(42, {10, 20, 30});
        assert(off_pf.lookup_predraft(42).empty());
    }

    // 2. Enabled: cache hit on predicted accepted token 42; miss on 99
    SpecSpecConfig cfg;
    cfg.enabled = true;
    SpecSpecPrefetcher pf(cfg);
    pf.cache_predraft(42, {10, 20, 30});

    assert((pf.lookup_predraft(42) == std::vector<int32_t>{10, 20, 30}));
    assert(pf.lookup_predraft(99).empty());

    std::cout << "[PASS] Speculative Speculative Decoding (arXiv:2603.03251, id 80) passed!\n";
    return 0;
}
