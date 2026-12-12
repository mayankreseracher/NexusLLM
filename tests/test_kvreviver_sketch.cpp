// KVReviver (arXiv:2512.17917, manifest id 29, Bucket 1):
// Proving test for reversible sketch-based KV token reconstruction (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] KVReviver (arXiv:2512.17917, id 29) Sketch Reconstruction...\n";

    const size_t head_dim = 4;
    const size_t sketch_dim = 2;
    std::vector<float> S = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f
    };
    std::vector<float> kv = {2.0f, -1.5f, 0.1f, 0.1f};

    // 1. Default-off check
    {
        KVReviverConfig off_cfg;
        assert(kvreviver_sketch_and_reconstruct(kv, S, head_dim, off_cfg).empty());
    }

    // 2. Enabled: reconstructs {2.0, -1.5, 0, 0} with high cosine similarity
    KVReviverConfig cfg;
    cfg.enabled = true;
    cfg.sketch_dim = sketch_dim;
    auto rec = kvreviver_sketch_and_reconstruct(kv, S, head_dim, cfg);
    assert(rec.size() == head_dim);
    assert(std::fabs(rec[0] - 2.0f) < 1e-5f && std::fabs(rec[1] + 1.5f) < 1e-5f);

    std::cout << "[PASS] KVReviver (arXiv:2512.17917, id 29) passed!\n";
    return 0;
}
