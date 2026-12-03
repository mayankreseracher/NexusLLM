#include "louver.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "=================================================================\n";
    std::cout << " Louver (arXiv:2605.06763) Halfspace Range-Search Verification\n";
    std::cout << "=================================================================\n\n";

    constexpr size_t NUM_BLOCKS = 32;
    constexpr size_t NUM_LAYERS = 2;
    constexpr size_t NUM_HEADS = 2;
    constexpr size_t HEAD_DIM = 64;

    PagedKVCacheManager kv_mgr(NUM_BLOCKS + 4, NUM_LAYERS, NUM_HEADS, HEAD_DIM);
    std::vector<int32_t> block_table = kv_mgr.allocate_blocks(NUM_BLOCKS);
    assert(block_table.size() == NUM_BLOCKS);

    std::mt19937 rng(42);
    std::normal_distribution<float> noise_dist(0.0f, 0.08f);

    std::vector<float> q_vec(HEAD_DIM, 0.0f);
    for (size_t d = 0; d < HEAD_DIM; ++d) {
        q_vec[d] = (d % 2 == 0) ? 0.25f : -0.15f;
    }

    // Populate 32 blocks x 16 tokens = 512 keys; inject 3 needle pages exceeding tau=3.0
    const std::unordered_set<size_t> needle_blocks = {3, 14, 25};
    const size_t stride = NUM_HEADS * BLOCK_SIZE * HEAD_DIM;

    for (size_t b = 0; b < NUM_BLOCKS; ++b) {
        KVBlock* blk = kv_mgr.get_block(block_table[b]);
        blk->ensure_storage(NUM_LAYERS, NUM_HEADS, HEAD_DIM, false);
        blk->tokens_occupied = BLOCK_SIZE;
        float* k_base = blk->key_data + (0 * stride) + (0 * BLOCK_SIZE * HEAD_DIM);

        for (size_t t = 0; t < BLOCK_SIZE; ++t) {
            float* k_t = k_base + t * HEAD_DIM;
            for (size_t d = 0; d < HEAD_DIM; ++d) {
                k_t[d] = noise_dist(rng);
            }
            if (needle_blocks.count(b) && t == 7) {
                for (size_t d = 0; d < HEAD_DIM; ++d) {
                    k_t[d] += 1.5f * q_vec[d]; // strong positive alignment <q, k> >> 3.0
                }
            }
        }
    }

    // Ground-truth brute-force halfspace scan: <q, k> >= tau
    const float tau = 3.0f;
    std::unordered_set<int32_t> truth_pages;
    for (size_t b = 0; b + 1 < NUM_BLOCKS; ++b) { // exclude recent_window_blocks=1
        KVBlock* blk = kv_mgr.get_block(block_table[b]);
        float* k_base = blk->key_data + (0 * stride) + (0 * BLOCK_SIZE * HEAD_DIM);
        for (size_t t = 0; t < BLOCK_SIZE; ++t) {
            const float* k_t = k_base + t * HEAD_DIM;
            float dot = 0.0f;
            for (size_t d = 0; d < HEAD_DIM; ++d) dot += q_vec[d] * k_t[d];
            if (dot >= tau) {
                truth_pages.insert(block_table[b]);
                break;
            }
        }
    }
    assert(truth_pages.size() == 3);

    // 1. Louver halfspace range search (S=4 subspaces, exact verification)
    LouverConfig cfg;
    cfg.num_subspaces = 4;
    cfg.verify_exact_keys = true;
    LouverIndexer louver(cfg);
    louver.index_blocks(0, 0, block_table, kv_mgr, HEAD_DIM);

    SparsityPartition part = louver.range_search_halfspace(
        q_vec.data(), HEAD_DIM, tau, block_table, kv_mgr, 0, 0, /*recent_window_blocks=*/1);

    std::unordered_set<int32_t> selected_set(part.selected_page_ids.begin(), part.selected_page_ids.end());
    for (int32_t tp : truth_pages) {
        assert(selected_set.count(tp) == 1 && "Louver violated zero-false-negative guarantee!");
    }
    assert(selected_set.count(block_table.back()) == 1); // recent window pinned
    assert(part.selected_page_ids.size() == truth_pages.size() + 1);
    assert(louver.pruned_by_bound() >= 25);

    std::cout << "[PASS] Gate 1: Zero false negatives (3/3 needle pages recalled, exact match with brute force)\n";
    std::cout << "[PASS] Gate 2: Bounding-ball pruning skipped " << louver.pruned_by_bound()
              << " / " << louver.total_pages_checked() << " non-intersecting pages\n";

    // 2. ISparseIndexer polymorphic drop-in test
    ISparseIndexer* base_ptr = &louver;
    SparsityPartition p_iface = base_ptr->index_query(
        0, q_vec.data(), HEAD_DIM, block_table, kv_mgr, 0, 0, 0.20f, 1);
    assert(!p_iface.selected_page_ids.empty());
    std::cout << "[PASS] Gate 3: ISparseIndexer::index_query selected "
              << p_iface.selected_page_ids.size() << " pages cleanly\n";

    // 3. Evict & reset
    louver.evict_page(block_table[3]);
    louver.reset();
    assert(louver.total_pages_checked() == 0 && louver.pruned_by_bound() == 0);
    std::cout << "[PASS] Gate 4: Page eviction & reset verified\n\n";
    std::cout << "[STATUS] LOUVER_VERIFIED\n";
    return 0;
}
