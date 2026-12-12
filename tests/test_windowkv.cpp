// WindowKV (arXiv:2503.17922, manifest id 32, Bucket 1):
// Proving test for group-wise localized KV window selection (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] WindowKV (arXiv:2503.17922, id 32) Window Selection...\n";

    std::vector<float> scores = {0.1f, 0.1f, 0.9f, 0.9f, 0.9f, 0.1f, 0.1f, 0.1f};

    // 1. Default-off check
    {
        WindowKVConfig off_cfg;
        assert(windowkv_select_window(scores, off_cfg).empty());
    }

    // 2. Enabled: window_size=3 -> must select contiguous indices {2, 3, 4}
    WindowKVConfig cfg;
    cfg.enabled = true;
    cfg.window_size = 3;
    auto win = windowkv_select_window(scores, cfg);
    assert((win == std::vector<size_t>{2, 3, 4}));

    std::cout << "[PASS] WindowKV (arXiv:2503.17922, id 32) passed!\n";
    return 0;
}
