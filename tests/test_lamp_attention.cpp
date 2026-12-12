// LampAttention (arXiv:2609.39361, manifest id 198, Bucket 8):
// Proving test for look-ahead mixed-precision FlashAttention decode (Sec. 3).

#include "transformer_ops.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] LampAttention (arXiv:2609.39361, id 198) Mixed-Precision...\n";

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

    std::vector<float> out_lamp(head_dim, 0.0f);
    TransformerOps::LampAttentionConfig off_cfg;
    assert(!TransformerOps::lamp_attention_decode(q.data(), k.data(), v.data(), seq_len, head_dim, scale, out_lamp.data(), off_cfg));

    TransformerOps::LampAttentionConfig cfg;
    cfg.enabled = true;
    cfg.block_size = 16;
    cfg.margin = 3.0f;
    assert(TransformerOps::lamp_attention_decode(q.data(), k.data(), v.data(), seq_len, head_dim, scale, out_lamp.data(), cfg));

    std::vector<float> out_ref(head_dim, 0.0f);
    TransformerOps::FlashAttention2Config ref_cfg;
    ref_cfg.enabled = true;
    ref_cfg.block_size = 16;
    assert(TransformerOps::flash_attention2_tiled_decode(q.data(), k.data(), v.data(), seq_len, head_dim, scale, out_ref.data(), ref_cfg));

    for (size_t d = 0; d < head_dim; ++d) {
        assert(std::fabs(out_lamp[d] - out_ref[d]) < 1e-2f);
    }

    std::cout << "[PASS] LampAttention (arXiv:2609.39361, id 198) passed!\n";
    return 0;
}
