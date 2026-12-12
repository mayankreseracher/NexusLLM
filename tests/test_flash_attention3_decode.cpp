// FlashAttention-3 (arXiv:2407.08608, manifest id 181, Bucket 8):
// Proving test for block-wise low-precision KV attention decode (Sec. 3.2-3.3).

#include "transformer_ops.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] FlashAttention-3 (arXiv:2407.08608, id 181) Low-Precision Decode...\n";

    const size_t seq_len = 32;
    const size_t head_dim = 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> q(head_dim, 0.5f);
    std::vector<float> k(seq_len * head_dim, 0.0f);
    std::vector<float> v(seq_len * head_dim, 0.0f);
    for (size_t t = 0; t < seq_len; ++t) {
        for (size_t d = 0; d < head_dim; ++d) {
            k[t * head_dim + d] = std::sin(0.15f * static_cast<float>(t + d));
            v[t * head_dim + d] = std::cos(0.15f * static_cast<float>(t * 2 + d));
        }
    }

    std::vector<float> out_fa3(head_dim, 0.0f);
    TransformerOps::FlashAttention3Config off_cfg;
    assert(!TransformerOps::flash_attention3_lowprec_decode(q.data(), k.data(), v.data(), seq_len, head_dim, scale, out_fa3.data(), off_cfg));

    TransformerOps::FlashAttention3Config cfg;
    cfg.enabled = true;
    cfg.block_size = 16;
    cfg.quant_levels = 127; // 8-bit symmetric
    assert(TransformerOps::flash_attention3_lowprec_decode(q.data(), k.data(), v.data(), seq_len, head_dim, scale, out_fa3.data(), cfg));

    // Compare against exact FP32 FlashAttention-2
    std::vector<float> out_ref(head_dim, 0.0f);
    TransformerOps::FlashAttention2Config ref_cfg;
    ref_cfg.enabled = true;
    ref_cfg.block_size = 16;
    assert(TransformerOps::flash_attention2_tiled_decode(q.data(), k.data(), v.data(), seq_len, head_dim, scale, out_ref.data(), ref_cfg));

    for (size_t d = 0; d < head_dim; ++d) {
        assert(std::fabs(out_fa3[d] - out_ref[d]) < 1e-2f);
    }

    std::cout << "[PASS] FlashAttention-3 (arXiv:2407.08608, id 181) passed!\n";
    return 0;
}
