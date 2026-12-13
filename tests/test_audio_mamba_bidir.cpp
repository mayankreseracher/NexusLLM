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
    // Asymmetric input {1, 0, 2}: fwd=[1.0, 0.5, 2.25], bwd=[1.5, 1.0, 2.0], avg=[1.25, 0.75, 2.125]
    auto y = bidirectional_audio_smooth({1.f, 0.f, 2.f}, cfg);
    assert(std::fabs(y[0] - 1.25f) < 1e-6f);
    assert(std::fabs(y[1] - 0.75f) < 1e-6f);
    assert(std::fabs(y[2] - 2.125f) < 1e-6f);
    AudioMambaConfig off;
    assert(!off.enabled);
    assert(bidirectional_audio_smooth({1.f, 2.f}, off) == std::vector<float>({1.f, 2.f}));

    std::cout << "[PASS] Audio Mamba Bidirectional Smoothing (arXiv:2406.03344, id 146) passed!" << std::endl;
    return 0;
}
