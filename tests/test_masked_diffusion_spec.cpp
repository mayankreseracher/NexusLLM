// Self-Speculative Masked Diffusion (arXiv:2510.03929, manifest id 73, Bucket 3):
// Proving test for the core mechanism in spec_attn.cpp.

#include "spec_attn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Self-Speculative Masked Diffusion (arXiv:2510.03929, id 73)..." << std::endl;

    std::vector<float> conf = {0.1f, 0.9f, 0.5f, 0.3f};
    MaskedDiffusionConfig off;
    assert(masked_diffusion_unmask_rounds(conf, off).empty());
    MaskedDiffusionConfig cfg; cfg.enabled = true; cfg.tokens_per_round = 2;
    auto rounds = masked_diffusion_unmask_rounds(conf, cfg);
    assert(rounds.size() == 2 && rounds[0][0] == 1 && rounds[0][1] == 2 && rounds[1][0] == 3);

    std::cout << "[PASS] Self-Speculative Masked Diffusion (arXiv:2510.03929, id 73) passed!" << std::endl;
    return 0;
}
