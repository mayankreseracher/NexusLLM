#include "fast_mtp.hpp"
#include "transformer_engine.hpp"
#include "memory_tier.hpp"
#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

void test_position_shared_weight_reuse() {
    std::cout << "[Test 1] FastMTP position-shared single-head multi-step drafting...\n";
    const size_t H = 32;
    const size_t V = 64;

    auto tier_mgr = std::make_shared<MemoryTierManager>(16 * 1024 * 1024, 64 * 1024 * 1024);
    auto kv_mgr = std::make_shared<PagedKVCacheManager>(16, 2, 2, H / 2);

    ModelMetadata meta;
    meta.hidden_size = H;
    meta.intermediate_size = 64;
    meta.num_hidden_layers = 2;
    meta.num_attention_heads = 2;
    meta.num_key_value_heads = 2;
    meta.vocab_size = V;

    TransformerEngine engine(tier_mgr, kv_mgr, meta);
    std::vector<int32_t> blocks = kv_mgr->allocate_blocks(2, 100);
    assert(blocks.size() == 2);

    // Register ONLY a single MTP head weight (`mtp.0.weight`, no mtp.1/2/3!)
    std::vector<float> single_mtp_head(V * H, 0.0f);
    for (size_t d = 0; d < std::min(H, V); ++d) {
        single_mtp_head[d * H + d] = 4.0f;
    }
    TensorShape head_shape;
    head_shape.dims = { V, H };
    assert(tier_mgr->register_parameter("mtp.0.weight", DataType::FP32, head_shape, single_mtp_head.data())
           == NexusStatus::SUCCESS);

    int32_t tok = engine.forward_token(1, 0, blocks, 0.0f);
    assert(tok >= 0);

    // Vanilla MTP (without FastMTP) stops after 1 token when mtp.1..3 are missing
    engine.set_fast_mtp_enabled(false);
    auto vanilla_drafts = engine.predict_mtp_draft(tok, 1, 4);
    assert(vanilla_drafts.size() == 1);

    // FastMTP reuses the single shared MTP head across all 4 recursive steps
    FastMtpConfig cfg;
    cfg.num_draft_steps = 4;
    cfg.recursive_hidden_fusion = true;
    cfg.decay_beta = 0.6f;
    engine.set_fast_mtp_enabled(true, cfg);
    assert(engine.is_fast_mtp_enabled());

    auto fast_drafts = engine.predict_mtp_draft(tok, 1, 4);
    assert(fast_drafts.size() == 4);
    for (int32_t dtok : fast_drafts) {
        assert(dtok >= 0 && dtok < static_cast<int32_t>(V));
    }

    std::cout << "  -> Vanilla drafts=" << vanilla_drafts.size()
              << ", FastMTP shared-weight drafts=" << fast_drafts.size() << " OK\n";
}

void test_fast_mtp_eh_proj_recursive_fusion() {
    std::cout << "[Test 2] FastMTP eh_proj [H, 2H] + enorm/hnorm recursive chain...\n";
    const size_t H = 32;
    const size_t V = 64;

    auto tier_mgr = std::make_shared<MemoryTierManager>(16 * 1024 * 1024, 64 * 1024 * 1024);
    auto kv_mgr = std::make_shared<PagedKVCacheManager>(16, 2, 2, H / 2);

    ModelMetadata meta;
    meta.hidden_size = H;
    meta.intermediate_size = 64;
    meta.num_hidden_layers = 2;
    meta.num_attention_heads = 2;
    meta.num_key_value_heads = 2;
    meta.vocab_size = V;

    TransformerEngine engine(tier_mgr, kv_mgr, meta);
    std::vector<int32_t> blocks = kv_mgr->allocate_blocks(2, 200);

    // Craft orthogonal embeddings for tokens 5 -> 6 -> 7 -> 8 -> 9:
    // embed(t) has peak at dimension t (for t < H)
    std::vector<float> custom_emb(V * H, 0.0f);
    for (size_t t = 0; t < H; ++t) {
        custom_emb[t * H + t] = 5.0f;
    }
    TensorShape emb_shape;
    emb_shape.dims = { V, H };
    assert(tier_mgr->register_parameter("token_embd.weight", DataType::FP32, emb_shape, custom_emb.data())
           == NexusStatus::SUCCESS);

    // Unit enorm, hnorm, output_norm
    std::vector<float> unit_norm(H, 1.0f);
    TensorShape norm_shape;
    norm_shape.dims = { H };
    assert(tier_mgr->register_parameter("mtp.enorm.weight", DataType::FP32, norm_shape, unit_norm.data())
           == NexusStatus::SUCCESS);
    assert(tier_mgr->register_parameter("mtp.hnorm.weight", DataType::FP32, norm_shape, unit_norm.data())
           == NexusStatus::SUCCESS);
    assert(tier_mgr->register_parameter("output_norm", DataType::FP32, norm_shape, unit_norm.data())
           == NexusStatus::SUCCESS);

    // eh_proj [H, 2H]: reads ONLY normalized token embedding slice [0..H) and shifts dimension d -> (d + 1) % H
    std::vector<float> eh_proj(H * 2 * H, 0.0f);
    for (size_t d = 0; d < H; ++d) {
        size_t next_d = (d + 1) % H;
        eh_proj[next_d * (2 * H) + d] = 1.0f;
    }
    TensorShape eh_shape;
    eh_shape.dims = { H, 2 * H };
    assert(tier_mgr->register_parameter("mtp.eh_proj.weight", DataType::FP32, eh_shape, eh_proj.data())
           == NexusStatus::SUCCESS);

    // Single shared MTP head: identity mapping dim d -> token d
    std::vector<float> shared_head(V * H, 0.0f);
    for (size_t d = 0; d < H; ++d) {
        shared_head[d * H + d] = 6.0f;
    }
    TensorShape head_shape;
    head_shape.dims = { V, H };
    assert(tier_mgr->register_parameter("mtp.weight", DataType::FP32, head_shape, shared_head.data())
           == NexusStatus::SUCCESS);

    FastMtpConfig cfg;
    cfg.num_draft_steps = 4;
    cfg.recursive_hidden_fusion = true;
    cfg.decay_beta = 0.6f;
    engine.set_fast_mtp_enabled(true, cfg);

    // Starting at current_token=5, eh_proj shifts e(5)->6, e(6)->7, e(7)->8, e(8)->9
    FastMtpDraftResult res = engine.predict_fast_mtp_draft(5, 1, 4);
    assert(res.tokens.size() == 4);
    assert(res.tokens[0] == 6);
    assert(res.tokens[1] == 7);
    assert(res.tokens[2] == 8);
    assert(res.tokens[3] == 9);
    assert(res.step_confidences.size() == 4);
    assert(res.step_confidences[0] > res.step_confidences[1]);
    assert(res.step_confidences[1] > res.step_confidences[2]);

    std::cout << "  -> Recursive chain from 5 produced ["
              << res.tokens[0] << ", " << res.tokens[1] << ", "
              << res.tokens[2] << ", " << res.tokens[3] << "] OK\n";
}

void test_fast_mtp_decay_loss_and_verify() {
    std::cout << "[Test 3] FastMTP exponential decay weighting, early-stop, & verify...\n";
    // Verify exponential decay loss formula: sum_k beta^k * loss_k
    std::vector<float> losses = {1.0f, 1.0f, 1.0f};
    float total_loss = FastMtpEngine::compute_decay_weighted_loss(losses, 0.6f);
    float expected = 1.0f + 0.6f + 0.36f;
    assert(std::fabs(total_loss - expected) < 1e-5f);

    const size_t H = 32;
    const size_t V = 64;
    auto tier_mgr = std::make_shared<MemoryTierManager>(16 * 1024 * 1024, 64 * 1024 * 1024);
    auto kv_mgr = std::make_shared<PagedKVCacheManager>(16, 2, 2, H / 2);

    ModelMetadata meta;
    meta.hidden_size = H;
    meta.intermediate_size = 64;
    meta.num_hidden_layers = 2;
    meta.num_attention_heads = 2;
    meta.num_key_value_heads = 2;
    meta.vocab_size = V;

    TransformerEngine engine(tier_mgr, kv_mgr, meta);
    std::vector<int32_t> blocks = kv_mgr->allocate_blocks(3, 300);

    int32_t tok = engine.forward_token(1, 0, blocks, 0.0f);

    // High confidence threshold prunes deeper beta^k-decayed steps cleanly
    FastMtpConfig cfg;
    cfg.num_draft_steps = 4;
    cfg.decay_beta = 0.6f;
    cfg.min_step_confidence = 0.0f;
    cfg.fallback_to_lm_head = true;
    engine.set_fast_mtp_enabled(true, cfg);

    auto drafts = engine.predict_mtp_draft(tok, 1, 4);
    assert(drafts.size() == 4);

    // Threshold larger than 1.0 cuts off immediately (edge guard)
    cfg.min_step_confidence = 1.5f;
    engine.set_fast_mtp_enabled(true, cfg);
    auto pruned = engine.predict_mtp_draft(tok, 1, 4);
    assert(pruned.empty());

    // Run speculative verification on the generated drafts
    auto vres = engine.forward_speculative_verify(tok, 1, drafts, blocks, 0.0f);
    assert(vres.bonus_or_correction_token >= 0 && vres.bonus_or_correction_token < static_cast<int32_t>(V));

    std::cout << "  -> Decay loss=" << total_loss
              << ", Verify bonus_tok=" << vres.bonus_or_correction_token << " OK\n";
}

int main() {
    std::cout << "=== FastMTP (arXiv:2509.18362) Verification Suite ===\n";
    test_position_shared_weight_reuse();
    test_fast_mtp_eh_proj_recursive_fusion();
    test_fast_mtp_decay_loss_and_verify();
    std::cout << "=== ALL FASTMTP TESTS PASSED ===\n";
    return 0;
}
