// Test: MPCache (arXiv:2501.06807, manifest id 31, Bucket 1)
#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

int main() {
    using namespace nexus;

    MPCacheConfig off_cfg;
    assert(!off_cfg.enabled);
    assert(mpcache_select_indices({1.0f, 2.0f, 3.0f}, off_cfg).empty());

    MPCacheConfig cfg;
    cfg.enabled = true;
    cfg.static_prefix_len = 2;
    cfg.keep_ratio = 0.5f; // 2 of 4 tail tokens

    std::vector<float> scores = {0.1f, 0.2f, 0.3f, 0.9f, 0.4f, 0.8f};
    auto kept = mpcache_select_indices(scores, cfg);
    // Expected: prefix {0, 1} + top 2 of tail {3 (0.9), 5 (0.8)}
    assert(kept.size() == 4);
    assert(kept[0] == 0 && kept[1] == 1 && kept[2] == 3 && kept[3] == 5);

    std::cout << "[PASS] MPCache (arXiv:2501.06807, id 31) passed!\n";
    return 0;
}
