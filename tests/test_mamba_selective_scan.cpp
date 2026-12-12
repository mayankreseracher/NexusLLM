// Mamba (arXiv:2312.00752, manifest id 141, Bucket 6):
// Proving test for Selective State Space Model (S6) ZOH discretization & selective scan (Sec. 3.2, Alg. 2).

#include "ssm_gdn.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Mamba (arXiv:2312.00752, id 141) Selective Scan...\n";

    const size_t D_in = 4;
    const size_t N = 2;
    std::vector<float> x(D_in, 1.0f);
    std::vector<float> delta_raw(D_in, 0.0f); // softplus(0) = ln(2)
    std::vector<float> A_log(D_in * N, 0.0f); // A = -exp(0) = -1
    std::vector<float> B(N, 1.0f);
    std::vector<float> C(N, 0.5f);
    std::vector<float> D_skip(D_in, 0.25f);
    std::vector<float> state(D_in * N, 0.0f);
    std::vector<float> y(D_in, 0.0f);

    // 1. Default-off check
    {
        MambaS6Layer off_layer;
        off_layer.selective_scan_step(x.data(), delta_raw.data(), A_log.data(),
                                      B.data(), C.data(), D_skip.data(), state.data(), y.data());
        assert(y[0] == 0.0f && state[0] == 0.0f);
    }

    // 2. Enabled selective scan step
    MambaS6Config cfg;
    cfg.enabled = true;
    cfg.d_inner = D_in;
    cfg.d_state = N;
    MambaS6Layer layer(cfg);

    layer.selective_scan_step(x.data(), delta_raw.data(), A_log.data(),
                              B.data(), C.data(), D_skip.data(), state.data(), y.data());

    const float dt = std::log(2.0f);
    const float expected_h = dt * 1.0f; // A_bar * 0 + dt * B * x
    const float expected_y = 0.25f * 1.0f + 2.0f * (0.5f * expected_h);
    assert(std::fabs(state[0] - expected_h) < 1e-5f);
    assert(std::fabs(y[0] - expected_y) < 1e-5f);

    // Step 2: state decays by exp(-dt) = 0.5 and accumulates again
    layer.selective_scan_step(x.data(), delta_raw.data(), A_log.data(),
                              B.data(), C.data(), D_skip.data(), state.data(), y.data());
    const float expected_h2 = 0.5f * expected_h + dt * 1.0f;
    assert(std::fabs(state[0] - expected_h2) < 1e-5f);

    std::cout << "[PASS] Mamba (arXiv:2312.00752, id 141) passed!\n";
    return 0;
}
