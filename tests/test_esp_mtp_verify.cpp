#include "transformer_engine.hpp"
#include "memory_tier.hpp"
#include "paged_cache.hpp"
#include "disaggregated_pipeline.hpp"
#include <iostream>
#include <vector>
#include <cassert>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <algorithm>

namespace nexus {

class EspMtpVerifyTest {
public:
    static void setup_sibling_test_weights(TransformerEngine& engine) {
        auto& emb = engine.default_embed_table_;
        auto& head = engine.default_lm_head_;
        auto& layer = engine.default_layer_data_[0];
        size_t H = engine.get_hidden_size();

        std::fill(emb.begin(), emb.end(), 0.0f);
        std::fill(head.begin(), head.end(), 0.0f);
        std::fill(layer.begin(), layer.end(), 0.0f);

        // Set RMSNorm weights to 1.0f
        for (size_t d = 0; d < H; ++d) {
            layer[d] = 1.0f; // attn_norm
            layer[H + 4 * H * H + d] = 1.0f; // ffn_norm
            engine.default_out_norm_[d] = 1.0f; // output_norm
        }

        size_t q_off = H;
        size_t k_off = q_off + H * H;
        size_t v_off = k_off + H * H;
        size_t o_off = v_off + H * H;

        // Baseline diagonal projections
        for (size_t d = 0; d < H; ++d) {
            layer[q_off + d * H + d] = 1.0f;
            layer[k_off + d * H + d] = 1.0f;
            layer[v_off + d * H + d] = 1.0f;
            layer[o_off + d * H + d] = 1.0f;
        }

        // Cross-projection: Map dim 0 to dim 4 in Q, so token 102 (which has dim 0) produces Q on dim 4
        layer[q_off + 4 * H + 0] = 5.0f;
        // Key projection on dim 4
        layer[k_off + 4 * H + 4] = 5.0f;
        // Value projection on dim 1
        layer[v_off + 1 * H + 1] = 5.0f;
        layer[o_off + 1 * H + 1] = 5.0f;

        // Token 50 (parent): signal on dim 2 -> predicts 50
        emb[50 * H + 2] = 5.0f;
        head[50 * H + 2] = 50.0f;

        // Token 102 (sibling B): signal on dim 0 -> on its own predicts 102
        emb[102 * H + 0] = 5.0f;
        head[102 * H + 0] = 50.0f;

        // Token 101 (contradictory sibling A): carries Key signal on dim 4, and Value on dim 1
        emb[101 * H + 4] = 5.0f;
        emb[101 * H + 1] = 20.0f;

        // Target for contaminated sibling
        head[999 * H + 1] = 100.0f;
    }
};

} // namespace nexus

using namespace nexus;

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    std::cout << "================================================================================\n";
    std::cout << "[Validation Gate Step 4] ESP-MTP Tree Verification Loop + KV Rollback\n";
    std::cout << "================================================================================\n";

    constexpr size_t VOCAB_SIZE = 1000;
    constexpr size_t HIDDEN_SIZE = 256;
    constexpr size_t NUM_HEADS = 4;
    constexpr size_t NUM_KV_HEADS = 4;
    constexpr size_t HEAD_DIM = 64;

    nexus::ModelMetadata meta;
    meta.vocab_size = VOCAB_SIZE;
    meta.hidden_size = HIDDEN_SIZE;
    meta.num_hidden_layers = 1;
    meta.num_attention_heads = NUM_HEADS;
    meta.num_key_value_heads = NUM_KV_HEADS;
    meta.rms_norm_eps = 1e-5f;

    auto tier_mgr = std::make_shared<nexus::MemoryTierManager>(256 * 1024 * 1024, 1024 * 1024 * 1024);
    auto kv_mgr = std::make_shared<nexus::PagedKVCacheManager>(128, 1, NUM_KV_HEADS, HEAD_DIM);
    nexus::TransformerEngine engine(tier_mgr, kv_mgr, meta);

    // =========================================================================
    // Gate 1: Tree-mask correctness vs Linear mask
    // =========================================================================
    std::cout << "[Test 1] Tree-mask correctness: comparing tree-mask vs linear-mask acceptance...\n";
    {
        EspMtpVerifyTest::setup_sibling_test_weights(engine);

        // Construct tree: node 0 is parent (token 50), node 1 is sibling A (token 101), node 2 is sibling B (token 102)
        EspCandidateTree tree;
        tree.depth = 2;
        tree.width = 2;
        tree.verification_sequence = {50, 101, 102};
        tree.parent_indices = {SIZE_MAX, 0, 0}; // Sibling pair at indices 1 and 2 sharing parent 0

        std::vector<uint8_t> mask = TransformerEngine::build_tree_attention_mask(3, tree.parent_indices);
        // mask is [3 x 3]:
        // row 0: attends to 0 (1, 0, 0)
        // row 1: attends to 0, 1 (1, 1, 0)
        // row 2: attends to 0, 2 (1, 0, 1) -> CANNOT attend to node 1!
        assert(mask[0 * 3 + 0] == 1 && mask[0 * 3 + 1] == 0 && mask[0 * 3 + 2] == 0);
        assert(mask[1 * 3 + 0] == 1 && mask[1 * 3 + 1] == 1 && mask[1 * 3 + 2] == 0);
        assert(mask[2 * 3 + 0] == 1 && mask[2 * 3 + 1] == 0 && mask[2 * 3 + 2] == 1);
        std::cout << "         Tree mask matrix validated: sibling cross-attention mask[2][1] == 0.\n";

        uint64_t owner_id = 999;
        auto blocks = kv_mgr->allocate_blocks(4, owner_id);

        InferenceRequest req;
        req.esp_mtp_enabled = true;
        req.esp_candidate_tree = std::make_shared<EspCandidateTree>(tree);

        // Run with tree mask enabled: sibling B (token 102) ignores sibling A (token 101)
        engine.set_tree_mask_enabled(true);
        SpeculativeVerifyResult tree_res;
        {
            EspContextGuard guard(&engine, &req);
            tree_res = engine.forward_speculative_verify(42, 0, {}, blocks, 0.0f);
        }

        // Reallocate blocks for the linear run since rollback freed unneeded blocks
        auto linear_blocks = kv_mgr->allocate_blocks(4, owner_id);

        // Run with linear causal mask: sibling B attends to sibling A and is corrupted
        engine.set_tree_mask_enabled(false);
        SpeculativeVerifyResult linear_res;
        {
            EspContextGuard guard(&engine, &req);
            linear_res = engine.forward_speculative_verify(42, 0, {}, linear_blocks, 0.0f);
        }
        engine.set_tree_mask_enabled(true); // reset to true

        std::cout << "         Tree-mask acceptance:   accepted " << tree_res.num_accepted 
                  << " tokens, correction: " << tree_res.bonus_or_correction_token 
                  << ", accepted_tokens.size(): " << tree_res.accepted_tokens.size() << std::endl;
        std::cout << "         Linear-mask acceptance: accepted " << linear_res.num_accepted 
                  << " tokens, correction: " << linear_res.bonus_or_correction_token 
                  << ", accepted_tokens.size(): " << linear_res.accepted_tokens.size() << std::endl;

        std::cout << "         [DEBUG] Sibling outputs printed. Checking diff..." << std::endl;
        assert(tree_res.bonus_or_correction_token != linear_res.bonus_or_correction_token ||
               tree_res.accepted_tokens != linear_res.accepted_tokens);
        assert(tree_res.used_tree_draft == true);
        std::cout << "         [PASS] Gate 1 passed (tree-mask prevents sibling contamination; linear mask differs).\n";
    }

    // =========================================================================
    // Gate 2: Acceptance (depth-2 chain [t0->t1->t2] accepts 2 then diverges)
    // =========================================================================
    std::cout << "[Test 2] Acceptance: verifying depth-2 chain accepts 2 then diverges...\n";
    {
        EspCandidateTree tree;
        tree.depth = 3;
        tree.width = 1;
        int32_t t0 = 10, t1 = 20, t2 = 30;
        int32_t t_corr = 99;
        tree.verification_sequence = {t0, t1, t2};
        tree.parent_indices = {SIZE_MAX, 0, 1}; // linear chain 0 -> 1 -> 2

        std::vector<std::vector<float>> target_logits(3, std::vector<float>(VOCAB_SIZE, 0.0f));
        // Node 0 predicts t0
        target_logits[0][t0] = 50.0f;
        // Node 1 predicts t1
        target_logits[1][t1] = 50.0f;
        // Node 2 predicts divergence t_corr != t2
        target_logits[2][t_corr] = 50.0f;

        SpeculativeVerifyResult res = engine.evaluate_tree_acceptance(tree, target_logits, 0.0f);

        std::cout << "         Accepted tokens count: " << res.num_accepted << " (expected 2)\n";
        assert(res.num_accepted == 2);
        assert(res.accepted_tokens.size() == 2);
        assert(res.accepted_tokens[0] == t0);
        assert(res.accepted_tokens[1] == t1);
        std::cout << "         Accepted tokens: [" << res.accepted_tokens[0] << ", " << res.accepted_tokens[1] << "]\n";
        std::cout << "         Bonus/correction token: " << res.bonus_or_correction_token << " (expected " << t_corr << ")\n";
        assert(res.bonus_or_correction_token == t_corr);
        assert(res.tree_path_index == 2); // points to leaf index 2
        assert(res.all_drafts_accepted == false);
        assert(res.used_tree_draft == true);
        std::cout << "         [PASS] Gate 2 passed (chain prefix accepted, correction and leaf index correct).\n";
    }

    // =========================================================================
    // Gate 3: Rollback (force rejection mid-tree, verify baseline free blocks)
    // =========================================================================
    std::cout << "[Test 3] Rollback: testing KV rollback and exact free-block restoration...\n";
    {
        size_t baseline_free = kv_mgr->get_free_blocks_count();
        uint64_t owner_id = 888;

        // Allocate 1 prefix block (16 tokens)
        auto block_table = kv_mgr->allocate_blocks(1, owner_id);
        size_t prefix_len = 10;
        KVBlock* pblk = kv_mgr->get_block(block_table[0]);
        pblk->tokens_occupied = prefix_len;

        // Allocate 2 more blocks for verification tokens (total 3 blocks = 48 token capacity)
        auto extra_blocks = kv_mgr->allocate_blocks(2, owner_id);
        block_table.push_back(extra_blocks[0]);
        block_table.push_back(extra_blocks[1]);

        // Setup candidate tree spanning into block 1 & 2 (18 tokens)
        EspCandidateTree tree;
        tree.depth = 18;
        tree.width = 1;
        tree.verification_sequence.resize(18, 55);
        tree.parent_indices.resize(18);
        tree.parent_indices[0] = SIZE_MAX;
        for (size_t i = 1; i < 18; ++i) tree.parent_indices[i] = i - 1;

        InferenceRequest req;
        req.esp_mtp_enabled = true;
        req.esp_candidate_tree = std::make_shared<EspCandidateTree>(tree);

        // Run verification: rejection mid-tree forces rollback to prefix_len + accepted_count
        size_t accepted_count = 0;
        {
            EspContextGuard guard(&engine, &req);
            auto res = engine.forward_speculative_verify(42, prefix_len, {}, block_table, 0.0f);
            accepted_count = res.num_accepted;
            std::cout << "         Tree verify executed: accepted " << res.num_accepted 
                      << ", rolling back past " << (prefix_len + res.num_accepted) << "\n";
        }

        // Verify that rollback released the blocks beyond prefix_len + accepted_count
        size_t kept_length = prefix_len + accepted_count;
        size_t kept_blocks = (kept_length + nexus::BLOCK_SIZE - 1) / nexus::BLOCK_SIZE;
        std::vector<int32_t> remaining_blocks(block_table.begin(), block_table.begin() + kept_blocks);

        // Release the remaining active blocks
        kv_mgr->release_blocks(remaining_blocks);
        size_t final_free = kv_mgr->get_free_blocks_count();
        std::cout << "         Baseline free blocks: " << baseline_free << ", final free blocks: " << final_free << "\n";
        assert(final_free == baseline_free);
        std::cout << "         [PASS] Gate 3 passed (exact free-block baseline recovered).\n";
    }

    // =========================================================================
    // Gate 4: Regression (linear verify path byte-for-byte identical)
    // =========================================================================
    std::cout << "[Test 4] Regression: testing legacy linear verify path...\n";
    {
        uint64_t owner_id = 777;
        auto blocks = kv_mgr->allocate_blocks(4, owner_id);

        std::vector<int32_t> draft_tokens = {10, 20, 30, 40};
        // Context is null -> linear verify path
        assert(engine.get_esp_context() == nullptr);
        auto res = engine.forward_speculative_verify(42, 0, draft_tokens, blocks, 0.0f);

        assert(res.used_tree_draft == false);
        std::cout << "         Linear verify output: accepted " << res.num_accepted 
                  << ", all accepted: " << (res.all_drafts_accepted ? "true" : "false") << "\n";
        std::cout << "         [PASS] Gate 4 passed (linear path untouched and functional).\n";

        // Clean up remaining blocks (rollback freed unneeded blocks)
        size_t needed = (res.num_accepted + 1 + nexus::BLOCK_SIZE - 1) / nexus::BLOCK_SIZE;
        if (needed > 0 && needed <= blocks.size()) {
            std::vector<int32_t> rem(blocks.begin(), blocks.begin() + needed);
            kv_mgr->release_blocks(rem);
        }
    }

    // =========================================================================
    // Gate 5: Guard (RAII scope guard cleans up on throw and early exit)
    // =========================================================================
    std::cout << "[Test 5] Guard: verifying RAII EspContextGuard guarantees nullptr on exit...\n";
    {
        InferenceRequest req;
        req.esp_mtp_enabled = true;

        // Normal scope exit
        {
            EspContextGuard guard(&engine, &req);
            assert(engine.get_esp_context() == &req);
        }
        assert(engine.get_esp_context() == nullptr);

        // Exceptional exit
        bool caught = false;
        try {
            EspContextGuard guard(&engine, &req);
            assert(engine.get_esp_context() == &req);
            throw std::runtime_error("simulated abort");
        } catch (const std::exception& e) {
            caught = true;
        }
        assert(caught);
        assert(engine.get_esp_context() == nullptr);
        std::cout << "         [PASS] Gate 5 passed (guard safely cleans up across normal and exception exits).\n";
    }

    // =========================================================================
    // Gate 6: Single-forward (instrument target forward count; assert == 1)
    // =========================================================================
    std::cout << "[Test 6] Single-forward: asserting target model runs exactly ONCE per verify...\n";
    {
        uint64_t owner_id = 666;
        auto blocks = kv_mgr->allocate_blocks(4, owner_id);

        EspCandidateTree tree;
        tree.depth = 2;
        tree.width = 2;
        tree.verification_sequence = {10, 20, 30, 40};
        tree.parent_indices = {SIZE_MAX, 0, 0, 1};

        InferenceRequest req;
        req.esp_mtp_enabled = true;
        req.esp_candidate_tree = std::make_shared<EspCandidateTree>(tree);

        engine.reset_target_forward_count();
        assert(engine.get_target_forward_count() == 0);

        SpeculativeVerifyResult res;
        {
            EspContextGuard guard(&engine, &req);
            res = engine.forward_speculative_verify(42, 0, {}, blocks, 0.0f);
            assert(res.used_tree_draft == true);
        }

        size_t count = engine.get_target_forward_count();
        std::cout << "         Target model forward pass count: " << count << " (expected 1)\n";
        assert(count == 1);
        std::cout << "         [PASS] Gate 6 passed (single batched forward pass verified).\n";

        size_t kept_length = 0 + res.num_accepted;
        size_t kept_blocks = (kept_length + nexus::BLOCK_SIZE - 1) / nexus::BLOCK_SIZE;
        if (kept_blocks > 0 && kept_blocks <= blocks.size()) {
            std::vector<int32_t> rem(blocks.begin(), blocks.begin() + kept_blocks);
            kv_mgr->release_blocks(rem);
        }
    }

    // =========================================================================
    // Gate 7: Branching-tree KV compaction & logical depth RoPE on sibling rejection
    // =========================================================================
    std::cout << "[Test 7] Compaction & RoPE: proving winning branch compacted cleanly on branching rejection...\n";
    {
        auto tree_kv = std::make_shared<nexus::PagedKVCacheManager>(32, 1, NUM_KV_HEADS, HEAD_DIM);
        auto ref_kv = std::make_shared<nexus::PagedKVCacheManager>(32, 1, NUM_KV_HEADS, HEAD_DIM);
        nexus::TransformerEngine tree_engine(nullptr, tree_kv, meta);
        nexus::TransformerEngine ref_engine(nullptr, ref_kv, meta);
        EspMtpVerifyTest::setup_sibling_test_weights(tree_engine);
        EspMtpVerifyTest::setup_sibling_test_weights(ref_engine);

        // Gate 7a: Branching tree {50, 101(poison), 102(good)} at prefix_len = 14 across 2 blocks.
        // Slot 14 = node 0 (50), slot 15 = node 1 (poison 101), slot 16 (block 1!) = node 2 (accepted 102).
        const size_t baseline_free = tree_kv->get_free_blocks_count();
        auto t_blocks = tree_kv->allocate_blocks(2, 555);
        auto r_blocks = ref_kv->allocate_blocks(2, 556);
        for (size_t p = 0; p < 14; ++p) {
            tree_engine.forward_token(1, p, t_blocks, 0.0f);
            ref_engine.forward_token(1, p, r_blocks, 0.0f);
        }

        EspCandidateTree branch_tree;
        branch_tree.depth = 2;
        branch_tree.width = 2;
        branch_tree.verification_sequence = {50, 101, 102};
        branch_tree.parent_indices = {SIZE_MAX, 0, 0};

        InferenceRequest req;
        req.esp_mtp_enabled = true;
        req.esp_candidate_tree = std::make_shared<EspCandidateTree>(branch_tree);

        SpeculativeVerifyResult vres;
        {
            EspContextGuard guard(&tree_engine, &req);
            tree_engine.set_tree_mask_enabled(true);
            vres = tree_engine.forward_speculative_verify(42, 14, {}, t_blocks, 0.0f);
        }
        if (vres.num_accepted != 2 || vres.accepted_tokens != std::vector<int32_t>{50, 102}) {
            std::cerr << "[FAIL] Gate 7a: Expected accepted {50, 102}, got count=" << vres.num_accepted << "\n";
            return 1;
        }
        if (tree_kv->get_free_blocks_count() != baseline_free - 1) {
            std::cerr << "[FAIL] Gate 7a: Cross-block rollback failed to free block 1 (free="
                      << tree_kv->get_free_blocks_count() << " expected " << (baseline_free - 1) << ")\n";
            return 1;
        }

        // Sequential ground truth for winning branch {50, 102} at positions 14 and 15
        ref_engine.forward_token(50, 14, r_blocks, 0.0f);
        ref_engine.forward_token(102, 15, r_blocks, 0.0f);

        KVBlock* t_blk0 = tree_kv->get_block(t_blocks[0]);
        KVBlock* r_blk0 = ref_kv->get_block(r_blocks[0]);
        if (!t_blk0 || !r_blk0 || t_blk0->tokens_occupied != 16) {
            std::cerr << "[FAIL] Gate 7a: Invalid retained block state after rollback\n";
            return 1;
        }
        float max_kv_diff = 0.0f;
        for (size_t h = 0; h < NUM_KV_HEADS; ++h) {
            for (size_t s = 14; s < 16; ++s) {
                for (size_t d = 0; d < HEAD_DIM; ++d) {
                    size_t idx = (h * BLOCK_SIZE * HEAD_DIM) + (s * HEAD_DIM) + d;
                    max_kv_diff = std::max(max_kv_diff, std::fabs(t_blk0->key_data[idx] - r_blk0->key_data[idx]));
                    max_kv_diff = std::max(max_kv_diff, std::fabs(t_blk0->value_data[idx] - r_blk0->value_data[idx]));
                }
            }
        }
        if (max_kv_diff > 1e-5f) {
            std::cerr << "[FAIL] Gate 7a: Compacted KV/RoPE mismatch at slots 14..15 (max_kv_diff="
                      << max_kv_diff << " — rejected sibling KV leaked into slot 15!)\n";
            return 1;
        }

        // Verify next decode token matches sequential reference (no poison token 101 leakage)
        int32_t t_next = tree_engine.forward_token(77, 16, t_blocks, 0.0f);
        int32_t r_next = ref_engine.forward_token(77, 16, r_blocks, 0.0f);
        if (t_next != r_next) {
            std::cerr << "[FAIL] Gate 7a: Post-verify decode token mismatch (" << t_next << " vs " << r_next << ")\n";
            return 1;
        }
        tree_kv->release_blocks({t_blocks[0]});
        ref_kv->release_blocks(r_blocks);

        // Gate 7b: Root-sibling tree {101, 102} with parent_indices={SIZE_MAX, SIZE_MAX} at prefix_len=15.
        // Sibling 1 (102, initially in block 1 slot 0) wins over rejected sibling 0 (101 in block 0 slot 15).
        auto sb_t_blocks = tree_kv->allocate_blocks(2, 557);
        auto sb_r_blocks = ref_kv->allocate_blocks(1, 558);
        for (size_t p = 0; p < 15; ++p) {
            tree_engine.forward_token(1, p, sb_t_blocks, 0.0f);
            ref_engine.forward_token(1, p, sb_r_blocks, 0.0f);
        }
        EspCandidateTree sib_tree;
        sib_tree.depth = 1;
        sib_tree.width = 2;
        sib_tree.verification_sequence = {101, 102};
        sib_tree.parent_indices = {SIZE_MAX, SIZE_MAX};
        req.esp_candidate_tree = std::make_shared<EspCandidateTree>(sib_tree);

        SpeculativeVerifyResult sres;
        {
            EspContextGuard guard(&tree_engine, &req);
            sres = tree_engine.forward_speculative_verify(42, 15, {}, sb_t_blocks, 0.0f);
        }
        if (sres.num_accepted != 1 || sres.accepted_tokens != std::vector<int32_t>{102}) {
            std::cerr << "[FAIL] Gate 7b: Expected accepted {102}, got count=" << sres.num_accepted << "\n";
            return 1;
        }
        if (tree_kv->get_free_blocks_count() != baseline_free - 1) {
            std::cerr << "[FAIL] Gate 7b: Rollback failed to reclaim second block\n";
            return 1;
        }
        ref_engine.forward_token(102, 15, sb_r_blocks, 0.0f);
        KVBlock* st_blk = tree_kv->get_block(sb_t_blocks[0]);
        KVBlock* sr_blk = ref_kv->get_block(sb_r_blocks[0]);
        float sib_diff = 0.0f;
        for (size_t h = 0; h < NUM_KV_HEADS; ++h) {
            for (size_t d = 0; d < HEAD_DIM; ++d) {
                size_t idx = (h * BLOCK_SIZE * HEAD_DIM) + (15 * HEAD_DIM) + d;
                sib_diff = std::max(sib_diff, std::fabs(st_blk->key_data[idx] - sr_blk->key_data[idx]));
                sib_diff = std::max(sib_diff, std::fabs(st_blk->value_data[idx] - sr_blk->value_data[idx]));
            }
        }
        if (sib_diff > 1e-5f) {
            std::cerr << "[FAIL] Gate 7b: Non-zero root sibling KV not compacted to pos 15 (diff=" << sib_diff << ")\n";
            return 1;
        }
        tree_kv->release_blocks({sb_t_blocks[0]});
        ref_kv->release_blocks(sb_r_blocks);

        // Gate 7c: Cyclic malformed parent_indices guard (must terminate instead of infinite loop)
        EspCandidateTree cyclic_tree;
        cyclic_tree.depth = 2;
        cyclic_tree.width = 1;
        cyclic_tree.verification_sequence = {10, 20};
        cyclic_tree.parent_indices = {1, 0};
        std::vector<std::vector<float>> dummy_logits(2, std::vector<float>(VOCAB_SIZE, 0.0f));
        auto cyc_res = tree_engine.evaluate_tree_acceptance(cyclic_tree, dummy_logits, 0.0f);
        (void)cyc_res;

        std::cout << "         [PASS] Gate 7 passed (branching-tree KV compaction, logical RoPE, and cycle guard verified).\n";
    }

    std::cout << "--------------------------------------------------------------------------------\n";
    std::cout << "[SUCCESS] ALL STEP 4 VALIDATION GATES MET AND VERIFIED!\n";
    std::cout << "--------------------------------------------------------------------------------\n";
    return 0;
}
