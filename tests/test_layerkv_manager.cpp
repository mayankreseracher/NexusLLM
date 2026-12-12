// LayerKV (arXiv:2410.00428, manifest id 20, Bucket 1):
// Proving test for layer-wise KV cache offloading & pipelined prefetching (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>

using namespace nexus;

int main() {
    std::cout << "[Test] LayerKV (arXiv:2410.00428, id 20) Layer Offloading...\n";

    // 1. Default-off check
    {
        LayerKVManager off_mgr;
        assert(!off_mgr.assign_layer(0, true));
    }

    // 2. Enabled: 8 layers, max 3 on GPU
    LayerKVConfig cfg;
    cfg.enabled = true;
    cfg.num_layers = 8;
    cfg.max_gpu_layers = 3;
    LayerKVManager mgr(cfg);

    for (size_t l = 0; l < 8; ++l) {
        assert(mgr.assign_layer(l, true));
    }
    assert(mgr.gpu_layer_count() == 3);
    assert(mgr.is_on_gpu(0) && mgr.is_on_gpu(1) && mgr.is_on_gpu(2));
    assert(!mgr.is_on_gpu(5));

    // Prefetch layer 5 -> promotes layer 5 to GPU while respecting max_gpu_layers
    assert(mgr.prefetch_layer(5));
    assert(mgr.is_on_gpu(5));
    assert(mgr.gpu_layer_count() == 3);

    std::cout << "[PASS] LayerKV (arXiv:2410.00428, id 20) passed!\n";
    return 0;
}
