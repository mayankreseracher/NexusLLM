// Decoding Speculative Decoding (arXiv:2402.01528, manifest id 79, Bucket 3):
// Proving test for analytical speedup & optimal draft-length (gamma*) selection (Sec. 3).

#include "spec_attn.hpp"
#include <cassert>
#include <iostream>

using namespace nexus;

int main() {
    std::cout << "[Test] Decoding Speculative Decoding (arXiv:2402.01528, id 79)...\n";

    // 1. Default-off check
    {
        OptimalSpecLenConfig off_cfg;
        assert(compute_optimal_speculative_length(0.8f, 0.1f, off_cfg) == 0);
    }

    // 2. Enabled: higher acceptance -> larger gamma*; higher draft cost -> smaller gamma*
    OptimalSpecLenConfig cfg;
    cfg.enabled = true;
    cfg.max_gamma = 12;

    size_t g_high_alpha = compute_optimal_speculative_length(0.9f, 0.1f, cfg);
    size_t g_low_alpha  = compute_optimal_speculative_length(0.4f, 0.1f, cfg);
    size_t g_high_cost  = compute_optimal_speculative_length(0.9f, 0.5f, cfg);
    assert(g_high_alpha > g_low_alpha);
    assert(g_high_alpha > g_high_cost);

    std::cout << "  gamma*(0.9,0.1)=" << g_high_alpha
              << ", gamma*(0.4,0.1)=" << g_low_alpha
              << ", gamma*(0.9,0.5)=" << g_high_cost << "\n";
    std::cout << "[PASS] Decoding Speculative Decoding (arXiv:2402.01528, id 79) passed!\n";
    return 0;
}
