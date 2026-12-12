// Lossless KV Cache Compression to 2% (arXiv:2410.15252, manifest id 19, Bucket 1):
// Proving test for exact sparse-index lossless KV compression & reconstruction (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Lossless KV 2% (arXiv:2410.15252, id 19) Compression...\n";

    std::vector<float> kv(100, 0.0f);
    kv[7] = 1.5f;
    kv[83] = -2.25f;

    // 1. Default-off check
    {
        LosslessKV2PctConfig off_cfg;
        assert(lossless_kv_compress(kv, off_cfg).original_len == 0);
    }

    // 2. Enabled: 2% density (2 / 100) and 100% lossless reconstruction
    LosslessKV2PctConfig cfg;
    cfg.enabled = true;
    auto comp = lossless_kv_compress(kv, cfg);
    assert(comp.values.size() == 2);
    auto rec = lossless_kv_decompress(comp);
    assert(rec == kv);

    std::cout << "[PASS] Lossless KV 2% (arXiv:2410.15252, id 19) passed!\n";
    return 0;
}
