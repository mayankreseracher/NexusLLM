// FlashAttention-2 (arXiv:2307.08691, manifest id 183, Bucket 8):
// Proving test for deferred-rescaling tiled online softmax decode (Sec. 3.1, Alg. 1).

#include "transformer_ops.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] FlashAttention-2 (arXiv:2307.08691, id 183) Tiled Decode...\n";

    const size_t seq_len = 40;
    const size_t head_dim = 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> q(head_dim, 0.5f);
    std::vector<float> k(seq_len * head_dim, 0.0f);
    std::vector<float> v(seq_len * head_dim, 0.0f);
    for (size_t t = 0; t < seq_len; ++t) {
        for (size_t d = 0; d < head_dim; ++d) {
            k[t * head_dim + d] = std::sin(0.1f * static_cast<float>(t + d));
            v[t * head_dim + d] = std::cos(0.1f * static_cast<float>(t * 2 + d));
        }
    }

    std::vector<float> out_fa2(head_dim, 0.0f);
    // 1. Default-off check
    TransformerOps::FlashAttention2Config off_cfg;
    assert(!TransformerOps::flash_attention2_tiled_decode(q.data(), k.data(), v.data(), seq_len, head_dim, scale, out_fa2.data(), off_cfg));

    // 2. Enabled FlashAttention-2
    TransformerOps::FlashAttention2Config cfg;
    cfg.enabled = true;
    cfg.block_size = 16;
    assert(TransformerOps::flash_attention2_tiled_decode(q.data(), k.data(), v.data(), seq_len, head_dim, scale, out_fa2.data(), cfg));

    // Reference exact attention
    std::vector<float> scores(seq_len, 0.0f);
    float max_s = -1e30f;
    for (size_t t = 0; t < seq_len; ++t) {
        float s = 0.0f;
        for (size_t d = 0; d < head_dim; ++d) s += q[d] * k[t * head_dim + d];
        scores[t] = s * scale;
        if (scores[t] > max_s) max_s = scores[t];
    }
    float sum_e = 0.0f;
    for (size_t t = 0; t < seq_len; ++t) {
        scores[t] = std::exp(scores[t] - max_s);
        sum_e += scores[t];
    }
    std::vector<float> out_ref(head_dim, 0.0f);
    for (size_t t = 0; t < seq_len; ++t) {
        const float w = scores[t] / sum_e;
        for (size_t d = 0; d < head_dim; ++d) out_ref[d] += w * v[t * head_dim + d];
    }

    for (size_t d = 0; d < head_dim; ++d) {
        assert(std::fabs(out_fa2[d] - out_ref[d]) < 1e-5f);
    }

    std::cout << "[PASS] FlashAttention-2 (arXiv:2307.08691, id 183) passed!\n";
    return 0;
}
