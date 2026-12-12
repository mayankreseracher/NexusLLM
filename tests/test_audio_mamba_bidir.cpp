// Audio Mamba Bidirectional Smoothing (arXiv:2406.03344, manifest id 146, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Audio Mamba Bidirectional Smoothing (arXiv:2406.03344, id 146)..." << std::endl;

    AudioMambaConfig cfg; cfg.enabled = true; cfg.decay = 0.5f;
    auto y = bidirectional_audio_smooth({1.f, 0.f, 0.f}, cfg);
    assert(std::fabs(y[0] - 0.875f) < 1e-6f);  // fwd 1.0, bwd 0.75 -> avg
    assert(std::fabs(y[2] - 0.375f) < 1e-6f);  // fwd 0.25, bwd 0.5 -> avg
    AudioMambaConfig off;
    assert(bidirectional_audio_smooth({1.f, 2.f}, off) == std::vector<float>({1.f, 2.f}));

    std::cout << "[PASS] Audio Mamba Bidirectional Smoothing (arXiv:2406.03344, id 146) passed!" << std::endl;
    return 0;
}
