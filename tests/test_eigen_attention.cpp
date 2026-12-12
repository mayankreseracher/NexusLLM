// Eigen Attention (arXiv:2408.05646, manifest id 42, Bucket 1):
// Proving test for low-rank orthogonal basis projection (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Eigen Attention (arXiv:2408.05646, id 42) Low-Rank Projection...\n";

    const size_t head_dim = 8;
    const size_t rank = 2;
    // Orthonormal basis U [8 x 2] spanning first two coordinates
    std::vector<float> U(head_dim * rank, 0.0f);
    U[0 * rank + 0] = 1.0f;
    U[1 * rank + 1] = 1.0f;

    std::vector<float> q = {2.0f, -3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> k = {1.5f,  4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // 1. Default-off check
    {
        EigenAttentionConfig off_cfg;
        assert(eigen_attention_project(q, U, head_dim, off_cfg).empty());
    }

    // 2. Enabled: 8 -> 2 compression, exact inner product preserved
    EigenAttentionConfig cfg;
    cfg.enabled = true;
    cfg.rank = rank;
    auto q_low = eigen_attention_project(q, U, head_dim, cfg);
    auto k_low = eigen_attention_project(k, U, head_dim, cfg);
    assert(q_low.size() == rank && k_low.size() == rank);

    float dot_low = q_low[0] * k_low[0] + q_low[1] * k_low[1];
    float dot_full = 2.0f * 1.5f + (-3.0f) * 4.0f;
    assert(std::fabs(dot_low - dot_full) < 1e-5f);

    std::cout << "[PASS] Eigen Attention (arXiv:2408.05646, id 42) passed!\n";
    return 0;
}
