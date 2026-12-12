// FlashMask (arXiv:2410.01359, manifest id 194, Bucket 8):
// Proving test for O(N) interval-based attention mask extension (Sec. 3).

#include "transformer_ops.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] FlashMask (arXiv:2410.01359, id 194) Interval Mask...\n";

    const size_t seq_len = 8;
    const size_t head_dim = 4;
    const float scale = 0.5f;

    std::vector<float> q = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> k(seq_len * head_dim, 0.0f);
    std::vector<float> v(seq_len * head_dim, 0.0f);
    // Tokens 0..3 have v={10,0,0,0} (masked out); tokens 4..7 have v={0,5,0,0} (allowed)
    for (size_t t = 0; t < 4; ++t) v[t * head_dim + 0] = 10.0f;
    for (size_t t = 4; t < 8; ++t) v[t * head_dim + 1] = 5.0f;

    std::vector<float> out(head_dim, 0.0f);
    TransformerOps::FlashMaskConfig off_cfg;
    assert(!TransformerOps::flashmask_tiled_decode(q.data(), k.data(), v.data(), seq_len, head_dim, scale, 4, 8, out.data(), off_cfg));

    TransformerOps::FlashMaskConfig cfg;
    cfg.enabled = true;
    cfg.block_size = 2;
    assert(TransformerOps::flashmask_tiled_decode(q.data(), k.data(), v.data(), seq_len, head_dim, scale, 4, 8, out.data(), cfg));
    assert(std::fabs(out[0]) < 1e-5f);
    assert(std::fabs(out[1] - 5.0f) < 1e-5f);

    std::cout << "[PASS] FlashMask (arXiv:2410.01359, id 194) passed!\n";
    return 0;
}
