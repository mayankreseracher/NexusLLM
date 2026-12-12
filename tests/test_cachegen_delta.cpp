// CacheGen (arXiv:2310.07240, manifest id 6, Bucket 1):
// Proving test for layer-wise adaptive bitwidth + temporal delta encoding (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

static double mse(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return s / static_cast<double>(a.size());
}

int main() {
    std::cout << "[Test] CacheGen (arXiv:2310.07240, id 6) Delta Encoding...\n";

    const size_t seq_len = 16;
    const size_t head_dim = 4;
    std::vector<float> kv(seq_len * head_dim, 0.0f);
    for (size_t t = 0; t < seq_len; ++t) {
        for (size_t d = 0; d < head_dim; ++d) {
            kv[t * head_dim + d] = std::sin(0.2f * static_cast<float>(t) + 0.7f * static_cast<float>(d));
        }
    }

    // 1. Default-off check
    {
        CacheGenConfig off_cfg;
        assert(cachegen_delta_encode_decode(0, kv, head_dim, off_cfg).empty());
    }

    // 2. Enabled: shallow layer (8-bit) has strictly lower reconstruction MSE than deep layer (4-bit)
    CacheGenConfig cfg;
    cfg.enabled = true;
    cfg.num_layers = 32;
    cfg.shallow_bits = 8;
    cfg.deep_bits = 4;
    cfg.anchor_step = 8;

    auto rec_shallow = cachegen_delta_encode_decode(2, kv, head_dim, cfg);
    auto rec_deep = cachegen_delta_encode_decode(28, kv, head_dim, cfg);
    double mse_shallow = mse(kv, rec_shallow);
    double mse_deep = mse(kv, rec_deep);
    std::cout << "  MSE shallow(8b)=" << mse_shallow << " vs deep(4b)=" << mse_deep << "\n";
    assert(mse_shallow < mse_deep);

    std::cout << "[PASS] CacheGen (arXiv:2310.07240, id 6) passed!\n";
    return 0;
}
