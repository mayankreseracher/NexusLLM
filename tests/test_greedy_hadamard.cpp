// Test: Greedy Hadamard Alignment (arXiv:2612.01389, manifest id 49, Bucket 2)
#include "quantization.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    using namespace nexus;

    GreedyHadamardConfig off_cfg;
    assert(!off_cfg.enabled);
    std::vector<float> x_off = {1.0f, 1.0f, 1.0f, 1.0f};
    assert(!greedy_hadamard_align(x_off, off_cfg));

    GreedyHadamardConfig cfg;
    cfg.enabled = true;
    cfg.max_iters = 4;

    // [1, 1, 1, 1] has L_inf = 2.0 under identity signs; greedy flip reduces L_inf to 1.0
    std::vector<float> x = {1.0f, 1.0f, 1.0f, 1.0f};
    assert(greedy_hadamard_align(x, cfg));

    float max_abs = 0.0f;
    for (float v : x) max_abs = std::max(max_abs, std::fabs(v));
    assert(max_abs <= 1.0f + 1e-5f);

    std::cout << "[PASS] Greedy Hadamard Alignment (arXiv:2612.01389, id 49) passed!\n";
    return 0;
}
