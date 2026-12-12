// RASD: Retrieval-Augmented Speculative Decoding (arXiv:2503.03434, manifest id 82, Bucket 3):
// Proving test for retrieval-augmented speculative drafting (Sec. 3).

#include "spec_attn.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] RASD (arXiv:2503.03434, id 82) Retrieval Drafting...\n";

    std::vector<int32_t> ctx = {1, 2, 10, 20, 30};
    std::vector<int32_t> retrieved = {99, 10, 20, 30, 40, 50, 60};

    // 1. Default-off check
    {
        RASDDrafter off_drafter;
        assert(off_drafter.draft_from_retrieval(ctx, retrieved).empty());
    }

    // 2. Enabled: suffix {10, 20, 30} matches -> drafts {40, 50, 60}
    RASDConfig cfg;
    cfg.enabled = true;
    cfg.match_len = 3;
    cfg.max_draft_len = 4;
    RASDDrafter drafter(cfg);

    auto draft = drafter.draft_from_retrieval(ctx, retrieved);
    assert((draft == std::vector<int32_t>{40, 50, 60}));

    // 3. Non-matching suffix -> empty
    assert(drafter.draft_from_retrieval({1, 2, 3}, retrieved).empty());

    std::cout << "[PASS] RASD (arXiv:2503.03434, id 82) passed!\n";
    return 0;
}
