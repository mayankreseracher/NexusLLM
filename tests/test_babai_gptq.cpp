// Test: Babai-GPTQ (arXiv:2507.18553, manifest id 52, Bucket 2)
#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    using namespace nexus;

    BabaiGPTQConfig off_cfg;
    assert(!off_cfg.enabled);
    assert(babai_nearest_plane_quantize({1.0f, 0.5f}, {1.0f, 0.0f, 0.0f, 1.0f}, off_cfg).empty());

    BabaiGPTQConfig cfg;
    cfg.enabled = true;
    cfg.bits = 4;

    std::vector<float> w = {0.73f, -0.41f, 0.25f};
    std::vector<float> R = {
        2.0f, 0.5f, 0.1f,
        0.0f, 1.5f, 0.3f,
        0.0f, 0.0f, 1.0f
    };

    auto q = babai_nearest_plane_quantize(w, R, cfg);
    assert(q.size() == 3);
    for (size_t i = 0; i < 3; ++i) {
        assert(std::isfinite(q[i]));
        assert(std::fabs(q[i] - w[i]) < 0.25f);
    }

    std::cout << "[PASS] Babai-GPTQ (arXiv:2507.18553, id 52) passed!\n";
    return 0;
}
