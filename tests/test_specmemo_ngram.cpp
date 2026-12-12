// SpecMemo (arXiv:2506.01986, manifest id 81, Bucket 3):
// Proving test for lightweight n-gram suffix-memoization speculative drafter (Sec. 3).

#include "spec_attn.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] SpecMemo (arXiv:2506.01986, id 81) N-gram Drafter...\n";

    std::vector<int32_t> history = {1, 2, 3, 4, 5, 6, 7};

    // 1. Default-off check
    {
        SpecMemoNgramCache off_cache;
        off_cache.observe_sequence(history);
        assert(off_cache.draft_next({1, 2, 3}).empty());
    }

    // 2. Enabled: 3-gram {1, 2, 3} -> drafts {4, 5, 6, 7}
    SpecMemoConfig cfg;
    cfg.enabled = true;
    cfg.ngram_order = 3;
    cfg.max_draft_len = 4;
    SpecMemoNgramCache cache(cfg);
    cache.observe_sequence(history);

    auto draft = cache.draft_next({99, 1, 2, 3});
    assert((draft == std::vector<int32_t>{4, 5, 6, 7}));
    assert(cache.draft_next({10, 11, 12}).empty());

    std::cout << "[PASS] SpecMemo (arXiv:2506.01986, id 81) passed!\n";
    return 0;
}
