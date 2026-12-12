// CoreQ (arXiv:2602.05902, manifest id 51, Bucket 2):
// Proving test for mismatch-corrected successive rounding (Sec. 3).

#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] CoreQ (arXiv:2602.05902, id 51) Successive Rounding...\n";

    std::vector<float> w = {0.50f, 0.50f, 0.50f, 0.95f};
    std::vector<float> x = {1.0f, 1.0f, 1.0f, 1.0f};

    // 1. Default-off check
    {
        CoreQConfig off_cfg;
        assert(QuantizationKernel::coreq_successive_round(w, x, off_cfg).empty());
    }

    // 2. Enabled: 3-bit CoreQ achieves strictly lower dot-product error than RTN
    CoreQConfig cfg;
    cfg.enabled = true;
    cfg.bits = 3;
    cfg.num_rounds = 2;
    auto q_coreq = QuantizationKernel::coreq_successive_round(w, x, cfg);
    assert(q_coreq.size() == 4);

    // RTN with scale = 0.95 / 3 = 0.31667 -> 0.50 rounds to 2*scale = 0.6333
    const float scale = 0.95f / 3.0f;
    double exact = 0.0, err_coreq = 0.0, err_rtn = 0.0;
    for (size_t i = 0; i < 4; ++i) {
        exact += w[i] * x[i];
        err_coreq += q_coreq[i] * x[i];
        err_rtn += std::round(w[i] / scale) * scale * x[i];
    }
    double d_coreq = std::fabs(exact - err_coreq);
    double d_rtn = std::fabs(exact - err_rtn);
    std::cout << "  Output err CoreQ=" << d_coreq << " vs RTN=" << d_rtn << "\n";
    assert(d_coreq < d_rtn);

    std::cout << "[PASS] CoreQ (arXiv:2602.05902, id 51) passed!\n";
    return 0;
}
