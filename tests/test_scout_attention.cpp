#include "memory_tier.hpp"
#include "paged_cache.hpp"
#include "quantization.hpp"
#include "disaggregated_pipeline.hpp"
#include "transformer_engine.hpp"
#include <cassert>
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

using namespace nexus;

static bool wait_for_scout_result(
    MemoryTierManager& tier_mgr,
    const std::string& req_id,
    size_t layer_idx,
    std::optional<ScoutBlockIndex>& out_idx,
    int timeout_ms = 1000) {
    auto start = std::chrono::steady_clock::now();
    int spin = 0;
    while (true) {
        out_idx = tier_mgr.poll_scout_result(req_id, layer_idx);
        if (out_idx.has_value()) {
            return true;
        }
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start).count();
        if (elapsed >= timeout_ms) {
            return false;
        }
        // On Windows sleep_for(1ms) rounds up to the ~15.6ms timer tick (> SCOUT_STALE_US),
        // so yield in short bursts first to observe freshly computed indices before yielding longer.
        if (spin < 500) {
            ++spin;
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
}

void test_scout_cpu_prescoring_ranking() {
    std::cout << "[Test 1] ScoutAttention CPU pre-scoring ranking & top-K...\n";
    auto tier_mgr = std::make_shared<MemoryTierManager>(16 * 1024 * 1024, 64 * 1024 * 1024);
    auto kv_mgr = std::make_shared<PagedKVCacheManager>(16, 4, 2, 16);
    tier_mgr->attach_kv_cache(kv_mgr);

    std::vector<int32_t> blocks = kv_mgr->allocate_blocks(3, 101);
    assert(blocks.size() == 3);

    // Populate TriAttentionPageMetadata on layer 1, heads 0..1 with distinct scores:
    // blocks[0] -> low score (norm 1.0, cos 0.2)
    // blocks[1] -> high score (norm 8.0, cos 0.9)
    // blocks[2] -> medium score (norm 4.0, cos 0.5)
    auto set_block_score = [&](int32_t bid, float norm, float cos_val) {
        KVBlock* blk = kv_mgr->get_block(bid);
        assert(blk != nullptr);
        blk->tokens_occupied = BLOCK_SIZE;
        blk->tri_meta_.resize(4 * 2); // 4 layers * 2 kv_heads
        for (size_t h = 0; h < 2; ++h) {
            auto& meta = blk->tri_meta_[1 * 2 + h];
            for (size_t t = 0; t < BLOCK_SIZE; ++t) {
                meta.token_norms[t] = norm;
                meta.center_cosines[t] = QuantizationKernel::fp32_to_fp16(cos_val);
            }
        }
    };

    set_block_score(blocks[0], 1.0f, 0.2f);
    set_block_score(blocks[1], 8.0f, 0.9f);
    set_block_score(blocks[2], 4.0f, 0.5f);

    ScoutScoreTask task;
    task.request_id = "req_rank";
    task.layer_idx = 1;
    task.candidate_block_ids = blocks;
    task.num_kv_heads = 2;
    task.top_k_blocks = 2;
    tier_mgr->submit_scout_task(std::move(task));

    std::optional<ScoutBlockIndex> res;
    assert(wait_for_scout_result(*tier_mgr, "req_rank", 1, res));
    assert(res.has_value());
    assert(!res->is_stale);
    assert(res->top_block_ids.size() == 2);
    assert(res->top_block_ids[0] == blocks[1]); // highest
    assert(res->top_block_ids[1] == blocks[2]); // second highest

    std::cout << "  -> Ranked blocks [" << res->top_block_ids[0]
              << ", " << res->top_block_ids[1] << "] (top-2 of 3) OK\n";
}

void test_scout_stale_recall_watchdog() {
    std::cout << "[Test 2] ScoutAttention stale-index recall watchdog...\n";
    auto tier_mgr = std::make_shared<MemoryTierManager>(16 * 1024 * 1024, 64 * 1024 * 1024);
    auto kv_mgr = std::make_shared<PagedKVCacheManager>(16, 4, 2, 16);
    tier_mgr->attach_kv_cache(kv_mgr);
    DisaggregatedControlPlane cp(kv_mgr);

    std::vector<int32_t> blocks = kv_mgr->allocate_blocks(2, 202);
    assert(blocks.size() == 2);

    ScoutScoreTask task;
    task.request_id = "req_stale";
    task.layer_idx = 0;
    task.candidate_block_ids = blocks;
    task.num_kv_heads = 2;
    tier_mgr->submit_scout_task(std::move(task));

    std::optional<ScoutBlockIndex> res;
    assert(wait_for_scout_result(*tier_mgr, "req_stale", 0, res));
    assert(!cp.trigger_scout_recall_if_stale("req_stale", 0, *tier_mgr, 2, 0));

    // Sleep past SCOUT_STALE_US (5 ms) and verify recall triggers
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    bool recalled = cp.trigger_scout_recall_if_stale("req_stale", 0, *tier_mgr, 2, 0);
    assert(recalled);

    // Wait briefly for the re-submitted task to refresh computed_at_us
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    auto refreshed = tier_mgr->poll_scout_result("req_stale", 0);
    assert(refreshed.has_value());
    assert(!refreshed->is_stale);
    assert(refreshed->computed_at_us > res->computed_at_us);

    std::cout << "  -> Stale index recalled & refreshed (" << res->computed_at_us
              << " -> " << refreshed->computed_at_us << ") OK\n";
}

void test_scout_transformer_engine_integration() {
    std::cout << "[Test 3] ScoutAttention TransformerEngine end-to-end forward...\n";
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
    engine.set_scout_attention_enabled(true, 2);
    assert(engine.is_scout_attention_enabled());
    assert(engine.get_scout_top_k_blocks() == 2);

    std::vector<int32_t> block_table = kv_mgr->allocate_blocks(3, 303);
    assert(block_table.size() == 3);

    int32_t tok = 1;
    for (size_t pos = 0; pos < 20; ++pos) {
        tok = engine.forward_token(tok, pos, block_table, 0.0f);
        assert(tok >= 0 && tok < static_cast<int32_t>(meta.vocab_size));
    }

    // Layer 1..3 should have been pre-scored asynchronously by the Scout CPU worker
    std::optional<ScoutBlockIndex> layer1_idx;
    assert(wait_for_scout_result(*tier_mgr, "default", 1, layer1_idx));
    assert(layer1_idx.has_value());
    assert(!layer1_idx->top_block_ids.empty());
    assert(layer1_idx->top_block_ids.size() <= 2);

    std::cout << "  -> Forwarded 20 tokens with ScoutAttention active (last_tok="
              << tok << ", cached_blocks=" << layer1_idx->top_block_ids.size() << ") OK\n";
}

int main() {
    std::cout << "=== ScoutAttention (arXiv:2603.27138) Verification Suite ===\n";
    test_scout_cpu_prescoring_ranking();
    test_scout_stale_recall_watchdog();
    test_scout_transformer_engine_integration();
    std::cout << "=== ALL SCOUTATTENTION TESTS PASSED ===\n";
    return 0;
}
