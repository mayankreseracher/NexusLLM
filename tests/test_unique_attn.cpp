#include "unique_attn.hpp"
#include "paged_cache.hpp"
#include "transformer_engine.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

static void write_page_keys(
    PagedKVCacheManager& kv_mgr,
    int32_t block_id,
    size_t layer_idx,
    size_t kv_head_idx,
    size_t head_dim,
    const std::vector<std::vector<float>>& token_keys) {
    KVBlock* blk = kv_mgr.get_block(block_id);
    assert(blk != nullptr);
    size_t n = std::min<size_t>(token_keys.size(), BLOCK_SIZE);
    size_t layer_stride = kv_mgr.get_num_heads() * BLOCK_SIZE * head_dim;
    float* k_base = blk->key_data + layer_idx * layer_stride + kv_head_idx * BLOCK_SIZE * head_dim;
    for (size_t t = 0; t < n; ++t) {
        for (size_t d = 0; d < head_dim; ++d) {
            k_base[t * head_dim + d] = token_keys[t][d];
        }
    }
    blk->tokens_occupied = n;
}

void test_unique_std_offset_disambiguates_diluted_mean() {
    std::cout << "[Test 1] UNIQUE offset-augmented scoring (mean + alpha * std)...\n";
    const size_t head_dim = 4;
    PagedKVCacheManager kv_mgr(16, 2, 1, head_dim);
    std::vector<int32_t> blocks = kv_mgr.allocate_blocks(2, 10);
    assert(blocks.size() == 2);

    // Page 0: all keys identical = (1, 0, 0, 0) -> mean=(1,0,0,0), std=(0,0,0,0)
    std::vector<std::vector<float>> keys_uniform(BLOCK_SIZE, {1.0f, 0.0f, 0.0f, 0.0f});
    write_page_keys(kv_mgr, blocks[0], 0, 0, head_dim, keys_uniform);

    // Page 1: same mean (1, 0, 0, 0), but half tokens are (4, 0, 0, 0) and half (-2, 0, 0, 0) -> std=(3,0,0,0)
    std::vector<std::vector<float>> keys_outlier(BLOCK_SIZE);
    for (size_t t = 0; t < BLOCK_SIZE; ++t) {
        keys_outlier[t] = (t % 2 == 0) ? std::vector<float>{4.0f, 0.0f, 0.0f, 0.0f}
                                       : std::vector<float>{-2.0f, 0.0f, 0.0f, 0.0f};
    }
    write_page_keys(kv_mgr, blocks[1], 0, 0, head_dim, keys_outlier);

    UniqueConfig cfg;
    cfg.std_offset_alpha = 1.0f;
    UniqueSparseIndexer indexer(cfg);
    indexer.index_blocks(0, 0, blocks, kv_mgr, head_dim);

    float q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float s0 = indexer.score_page(q, head_dim, 0, 0, blocks[0]);
    float s1 = indexer.score_page(q, head_dim, 0, 0, blocks[1]);

    // Expected: s0 = (1 + 0)/2 = 0.5, s1 = (1 + 3)/2 = 2.0
    assert(std::fabs(s0 - 0.5f) < 1e-4f);
    assert(std::fabs(s1 - 2.0f) < 1e-4f);
    assert(s1 > s0);

    std::cout << "  -> Uniform page score=" << s0 << ", Outlier page score=" << s1 << " OK\n";
}

void test_unique_topk_and_soft_mask() {
    std::cout << "[Test 2] UNIQUE top-k selection (sink+tail) & sigmoid soft-mask...\n";
    const size_t head_dim = 4;
    PagedKVCacheManager kv_mgr(16, 2, 1, head_dim);
    std::vector<int32_t> blocks = kv_mgr.allocate_blocks(5, 20);
    assert(blocks.size() == 5);

    // Block 0: sink (low dot), Block 1: low, Block 2: highest middle, Block 3: medium, Block 4: tail
    float vals[5] = {0.1f, 0.2f, 5.0f, 1.5f, 0.3f};
    for (size_t i = 0; i < 5; ++i) {
        std::vector<std::vector<float>> ks(BLOCK_SIZE, {vals[i], 0.0f, 0.0f, 0.0f});
        write_page_keys(kv_mgr, blocks[i], 0, 0, head_dim, ks);
    }

    UniqueConfig cfg;
    cfg.top_k_blocks = 3;
    cfg.keep_sink_block = true;
    cfg.recent_window_blocks = 1;
    cfg.soft_mask_temperature = 1.0f;
    UniqueSparseIndexer indexer(cfg);

    float q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    SparsityPartition part = indexer.select_top_k_pages(q, head_dim, blocks, kv_mgr, 0, 0);
    assert(part.selected_page_ids.size() == 3);
    // Must keep sink (blocks[0]), top-scoring middle (blocks[2]), and tail (blocks[4])
    assert(part.selected_page_ids[0] == blocks[0]);
    assert(part.selected_page_ids[1] == blocks[2]);
    assert(part.selected_page_ids[2] == blocks[4]);

    std::vector<float> scores = {0.1f, 0.2f, 5.0f, 1.5f, 0.3f};
    auto masks = indexer.compute_soft_masks(scores, 2); // tau_2 = 1.5
    assert(masks[2] > 0.9f);                  // 5.0 > 1.5
    assert(std::fabs(masks[3] - 0.5f) < 1e-4f); // 1.5 == tau_2 -> sigmoid(0) = 0.5
    assert(masks[0] < 0.5f);                  // 0.1 < 1.5

    std::cout << "  -> Selected [sink=" << blocks[0] << ", top=" << blocks[2]
              << ", tail=" << blocks[4] << "], soft-masks verified OK\n";
}

void test_unique_transformer_engine_integration() {
    std::cout << "[Test 3] UNIQUE TransformerEngine end-to-end forward...\n";
    auto tier_mgr = std::make_shared<MemoryTierManager>(32 * 1024 * 1024, 128 * 1024 * 1024);
    auto kv_mgr = std::make_shared<PagedKVCacheManager>(32, 4, 4, 32);

    ModelMetadata meta;
    meta.hidden_size = 128;
    meta.intermediate_size = 256;
    meta.num_hidden_layers = 4;
    meta.num_attention_heads = 4;
    meta.num_key_value_heads = 4;
    meta.vocab_size = 512;

    TransformerEngine engine(tier_mgr, kv_mgr, meta);
    engine.set_unique_sparse_enabled(true, 3, 1.0f);
    assert(engine.is_unique_sparse_enabled());

    std::vector<int32_t> block_table = kv_mgr->allocate_blocks(5, 30);
    assert(block_table.size() == 5);

    int32_t tok = 1;
    for (size_t pos = 0; pos < 20; ++pos) {
        tok = engine.forward_token(tok, pos, block_table, 0.0f);
        assert(tok >= 0 && tok < static_cast<int32_t>(meta.vocab_size));
    }

    assert(engine.get_unique_indexer().get_page_stats(0, 0, block_table[0]) != nullptr);
    std::cout << "  -> Forwarded 20 tokens with UNIQUE top-3 sparse attention (last_tok="
              << tok << ") OK\n";
}

int main() {
    std::cout << "=== UNIQUE (arXiv:2605.27740) Verification Suite ===\n";
    test_unique_std_offset_disambiguates_diluted_mean();
    test_unique_topk_and_soft_mask();
    test_unique_transformer_engine_integration();
    std::cout << "=== ALL UNIQUE TESTS PASSED ===\n";
    return 0;
}
