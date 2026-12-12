// Residual Vector Quantization for KV Cache (arXiv:2410.15704, manifest id 15, Bucket 1):
// Proving test for multi-stage RVQ reconstruction (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

static double l2_err(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

int main() {
    std::cout << "[Test] Residual VQ (arXiv:2410.15704, id 15) Multi-Stage RVQ...\n";

    std::vector<float> kv = {1.2f, -0.7f};
    std::vector<std::vector<float>> cb1 = {{1.0f, -1.0f}, {-1.0f, 1.0f}};
    std::vector<std::vector<float>> cb2 = {{0.2f, 0.3f}, {-0.2f, -0.3f}};

    // 1. Default-off check
    {
        ResidualVQConfig off_cfg;
        assert(residual_vq_encode_decode(kv, {cb1, cb2}, off_cfg).empty());
    }

    // 2. Enabled: 2-stage RVQ has strictly lower error than 1-stage VQ
    ResidualVQConfig cfg;
    cfg.enabled = true;
    auto rec1 = residual_vq_encode_decode(kv, {cb1}, cfg);
    auto rec2 = residual_vq_encode_decode(kv, {cb1, cb2}, cfg);

    double err1 = l2_err(kv, rec1);
    double err2 = l2_err(kv, rec2);
    std::cout << "  1-stage err=" << err1 << " vs 2-stage err=" << err2 << "\n";
    assert(err2 < err1);
    assert(err2 < 1e-6);

    std::cout << "[PASS] Residual VQ (arXiv:2410.15704, id 15) passed!\n";
    return 0;
}
