#include "tensor_parallel.hpp"
#include "forward_pass.hpp"
#include "nexus_abi.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

using namespace nexus;

#define NEXUS_CHECK(cond)                                                     \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__             \
                      << " failed: " << #cond << std::endl;                   \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

static TensorParallelConfig make_tp_cfg(size_t tp_size) {
    TensorParallelConfig cfg;
    cfg.tp_size = tp_size;
    return cfg;
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    NEXUS_CHECK(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

static void test_tp1_vs_forward_executor() {
    ModelMetadata meta;
    meta.hidden_size = 256;
    meta.intermediate_size = 512;
    meta.num_hidden_layers = 4;
    meta.num_attention_heads = 4;
    meta.num_key_value_heads = 4;
    meta.vocab_size = 1000;

    auto tier_mgr = std::make_shared<MemoryTierManager>(16ULL * 1024 * 1024, 32ULL * 1024 * 1024);
    auto kv_mgr = std::make_shared<PagedKVCacheManager>(64, 4, 4, 64);
    ForwardPassExecutor single_exec(tier_mgr, kv_mgr, meta);

    TensorParallelEngine tp1(make_tp_cfg(1), meta, 64, nullptr);
    NEXUS_CHECK(tp1.is_valid());

    auto blocks_single = kv_mgr->allocate_blocks(2);
    auto blocks_tp1 = tp1.allocate_blocks(2);

    std::vector<int32_t> prompt = { 12, 47, 105, 319, 88 };
    int32_t tok_single = single_exec.forward_prefill(prompt, blocks_single, 0.0f);
    int32_t tok_tp1 = tp1.forward_prefill(prompt, blocks_tp1, 0.0f);
    NEXUS_CHECK(tok_single == tok_tp1);

    for (size_t step = 0; step < 3; ++step) {
        size_t pos = prompt.size() + step;
        tok_single = single_exec.forward_token(tok_single, pos, blocks_single, 0.0f);
        tok_tp1 = tp1.forward_token(tok_tp1, pos, blocks_tp1, 0.0f);
        NEXUS_CHECK(tok_single == tok_tp1);
    }

    tp1.release_blocks(blocks_tp1);
    kv_mgr->release_blocks(blocks_single);
    std::cout << "  [OK] Test 1: TP=1 matches ForwardPassExecutor token-for-token" << std::endl;
}

static void test_tp2_and_tp4_logit_parity_and_memory() {
    ModelMetadata meta;
    meta.hidden_size = 256;
    meta.intermediate_size = 512;
    meta.num_hidden_layers = 4;
    meta.num_attention_heads = 4;
    meta.num_key_value_heads = 4;
    meta.vocab_size = 1000;

    TensorParallelEngine tp1(make_tp_cfg(1), meta, 64, nullptr);
    TensorParallelEngine tp2(make_tp_cfg(2), meta, 64, nullptr);
    TensorParallelEngine tp4(make_tp_cfg(4), meta, 64, nullptr);
    NEXUS_CHECK(tp1.is_valid() && tp2.is_valid() && tp4.is_valid());

    std::vector<int32_t> prompt = { 12, 47, 105, 319, 512 };
    auto b1 = tp1.allocate_blocks(2);
    auto b2 = tp2.allocate_blocks(2);
    auto b4 = tp4.allocate_blocks(2);

    auto l1 = tp1.forward_sequence_logits(prompt, b1);
    auto l2 = tp2.forward_sequence_logits(prompt, b2);
    auto l4 = tp4.forward_sequence_logits(prompt, b4);

    float d12 = max_abs_diff(l1, l2);
    float d14 = max_abs_diff(l1, l4);
    NEXUS_CHECK(d12 < 1e-4f);
    NEXUS_CHECK(d14 < 1e-4f);

    int32_t t1 = TransformerOps::sample_logits(l1.data(), l1.size(), 0.0f);
    int32_t t2 = TransformerOps::sample_logits(l2.data(), l2.size(), 0.0f);
    int32_t t4 = TransformerOps::sample_logits(l4.data(), l4.size(), 0.0f);
    NEXUS_CHECK(t1 == t2 && t1 == t4);

    for (size_t step = 0; step < 4; ++step) {
        size_t pos = prompt.size() + step;
        t1 = tp1.forward_token(t1, pos, b1, 0.0f);
        t2 = tp2.forward_token(t2, pos, b2, 0.0f);
        t4 = tp4.forward_token(t4, pos, b4, 0.0f);
        NEXUS_CHECK(t1 == t2 && t1 == t4);
        NEXUS_CHECK(max_abs_diff(tp1.last_logits(), tp2.last_logits()) < 1e-4f);
        NEXUS_CHECK(max_abs_diff(tp1.last_logits(), tp4.last_logits()) < 1e-4f);
    }

    auto st1 = tp1.get_stats();
    auto st2 = tp2.get_stats();
    auto st4 = tp4.get_stats();

    NEXUS_CHECK(st2.enabled && st4.enabled);
    NEXUS_CHECK(st2.per_rank_weight_bytes < st1.per_rank_weight_bytes);
    NEXUS_CHECK(st4.per_rank_weight_bytes < st2.per_rank_weight_bytes);
    NEXUS_CHECK(st2.weight_memory_reduction_ratio > 1.5);
    NEXUS_CHECK(st4.weight_memory_reduction_ratio > 2.5);
    NEXUS_CHECK(st2.per_rank_kv_bytes == st1.per_rank_kv_bytes / 2);
    NEXUS_CHECK(st4.per_rank_kv_bytes == st1.per_rank_kv_bytes / 4);
    NEXUS_CHECK(st2.total_allreduce_calls == 2 * meta.num_hidden_layers * 9);
    NEXUS_CHECK(st2.total_allgather_calls == 9);

    tp1.release_blocks(b1);
    tp2.release_blocks(b2);
    tp4.release_blocks(b4);

    std::cout << "  [OK] Test 2: TP=2/TP=4 vs TP=1 logit max_diff=(" << d12 << ", " << d14
              << "), mem_ratio=(" << st2.weight_memory_reduction_ratio << "x, "
              << st4.weight_memory_reduction_ratio << "x)" << std::endl;
}

static void test_gqa_replication_and_uneven_partition() {
    {
        ModelMetadata gqa;
        gqa.is_loaded = true;
        gqa.hidden_size = 256;
        gqa.intermediate_size = 384;
        gqa.num_hidden_layers = 2;
        gqa.num_attention_heads = 8;
        gqa.num_key_value_heads = 2;
        gqa.vocab_size = 256;

        TensorParallelEngine tp1(make_tp_cfg(1), gqa, 32, nullptr);
        TensorParallelEngine tp4(make_tp_cfg(4), gqa, 32, nullptr);
        NEXUS_CHECK(tp1.is_valid() && tp4.is_valid());
        NEXUS_CHECK(tp4.rank_context(0).spec.kv_replicated_across_group);
        NEXUS_CHECK(tp4.rank_context(0).spec.kv_head_start == 0);
        NEXUS_CHECK(tp4.rank_context(1).spec.kv_head_start == 0);
        NEXUS_CHECK(tp4.rank_context(2).spec.kv_head_start == 1);
        NEXUS_CHECK(tp4.rank_context(3).spec.kv_head_start == 1);

        auto b1 = tp1.allocate_blocks(2);
        auto b4 = tp4.allocate_blocks(2);
        std::vector<int32_t> prompt = { 3, 19, 44, 128 };
        auto l1 = tp1.forward_sequence_logits(prompt, b1);
        auto l4 = tp4.forward_sequence_logits(prompt, b4);
        float diff = max_abs_diff(l1, l4);
        NEXUS_CHECK(diff < 1e-4f);
        tp1.release_blocks(b1);
        tp4.release_blocks(b4);
    }

    {
        ModelMetadata uneven;
        uneven.is_loaded = true;
        uneven.hidden_size = 192;
        uneven.intermediate_size = 100;
        uneven.num_hidden_layers = 2;
        uneven.num_attention_heads = 6;
        uneven.num_key_value_heads = 3;
        uneven.vocab_size = 101;

        TensorParallelEngine tp1(make_tp_cfg(1), uneven, 32, nullptr);
        TensorParallelEngine tp3(make_tp_cfg(3), uneven, 32, nullptr);
        NEXUS_CHECK(tp1.is_valid() && tp3.is_valid());
        NEXUS_CHECK(tp3.rank_context(0).spec.local_inter_size == 34);
        NEXUS_CHECK(tp3.rank_context(1).spec.local_inter_size == 33);
        NEXUS_CHECK(tp3.rank_context(2).spec.local_inter_size == 33);
        NEXUS_CHECK(tp3.rank_context(0).spec.local_vocab_size == 34);
        NEXUS_CHECK(tp3.rank_context(1).spec.local_vocab_size == 34);
        NEXUS_CHECK(tp3.rank_context(2).spec.local_vocab_size == 33);

        auto b1 = tp1.allocate_blocks(2);
        auto b3 = tp3.allocate_blocks(2);
        std::vector<int32_t> prompt = { 1, 17, 63, 99 };
        auto l1 = tp1.forward_sequence_logits(prompt, b1);
        auto l3 = tp3.forward_sequence_logits(prompt, b3);
        float diff = max_abs_diff(l1, l3);
        NEXUS_CHECK(diff < 1e-4f);
        tp1.release_blocks(b1);
        tp3.release_blocks(b3);
    }

    ModelMetadata bad;
    bad.hidden_size = 192;
    bad.intermediate_size = 256;
    bad.num_hidden_layers = 2;
    bad.vocab_size = 64;
    bad.num_attention_heads = 6;
    bad.num_key_value_heads = 2;
    TensorParallelEngine bad_tp(make_tp_cfg(4), bad, 16, nullptr);
    NEXUS_CHECK(!bad_tp.is_valid());

    std::cout << "  [OK] Test 3: GQA KV-replication (TP=4, KV=2) & uneven TP=3 parity verified" << std::endl;
}

static void test_quantized_sharding_from_tier_manager() {
    ModelMetadata meta;
    meta.is_loaded = true;
    meta.hidden_size = 128;
    meta.intermediate_size = 256;
    meta.num_hidden_layers = 2;
    meta.num_attention_heads = 4;
    meta.num_key_value_heads = 4;
    meta.vocab_size = 64;

    auto src_tier = std::make_shared<MemoryTierManager>(16ULL * 1024 * 1024, 32ULL * 1024 * 1024);

    std::vector<uint16_t> emb_f16(meta.vocab_size * meta.hidden_size);
    std::vector<uint16_t> lm_f16(meta.vocab_size * meta.hidden_size);
    for (size_t i = 0; i < emb_f16.size(); ++i) {
        emb_f16[i] = QuantizationKernel::fp32_to_fp16(std::sin(i * 0.07f) * 0.3f);
        lm_f16[i] = QuantizationKernel::fp32_to_fp16(std::cos(i * 0.11f) * 0.3f);
    }
    src_tier->register_parameter("token_embd", DataType::FP16, TensorShape{{meta.vocab_size, meta.hidden_size}}, emb_f16.data());
    src_tier->register_parameter("lm_head", DataType::FP16, TensorShape{{meta.vocab_size, meta.hidden_size}}, lm_f16.data());

    std::vector<float> out_norm(meta.hidden_size, 1.0f);
    src_tier->register_parameter("output_norm", DataType::FP32, TensorShape{{meta.hidden_size}}, out_norm.data());

    auto make_q8_matrix = [](size_t rows, size_t cols, uint32_t seed) -> std::vector<BlockQ8_0> {
        const size_t bpr = cols / 32;
        std::vector<BlockQ8_0> buf(rows * bpr);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t b = 0; b < bpr; ++b) {
                BlockQ8_0& blk = buf[r * bpr + b];
                blk.d = QuantizationKernel::fp32_to_fp16(0.01f * (1.0f + ((r + b + seed) % 5)));
                for (size_t k = 0; k < 32; ++k) {
                    int val = static_cast<int>((r * 7 + b * 11 + k * 3 + seed) % 25) - 12;
                    blk.qs[k] = static_cast<int8_t>(val);
                }
            }
        }
        return buf;
    };

    for (size_t l = 0; l < meta.num_hidden_layers; ++l) {
        std::string pfx = "layers." + std::to_string(l) + ".";
        std::vector<float> n(meta.hidden_size, 1.0f);
        src_tier->register_parameter(pfx + "attn_norm", DataType::FP32, TensorShape{{meta.hidden_size}}, n.data());
        src_tier->register_parameter(pfx + "ffn_norm", DataType::FP32, TensorShape{{meta.hidden_size}}, n.data());

        auto q_buf = make_q8_matrix(meta.hidden_size, meta.hidden_size, static_cast<uint32_t>(l * 10 + 1));
        auto k_buf = make_q8_matrix(meta.hidden_size, meta.hidden_size, static_cast<uint32_t>(l * 10 + 2));
        auto v_buf = make_q8_matrix(meta.hidden_size, meta.hidden_size, static_cast<uint32_t>(l * 10 + 3));
        auto o_buf = make_q8_matrix(meta.hidden_size, meta.hidden_size, static_cast<uint32_t>(l * 10 + 4));
        auto g_buf = make_q8_matrix(meta.intermediate_size, meta.hidden_size, static_cast<uint32_t>(l * 10 + 5));
        auto u_buf = make_q8_matrix(meta.intermediate_size, meta.hidden_size, static_cast<uint32_t>(l * 10 + 6));
        auto d_buf = make_q8_matrix(meta.hidden_size, meta.intermediate_size, static_cast<uint32_t>(l * 10 + 7));

        src_tier->register_parameter(pfx + "wq", DataType::GGUF_Q8_0, TensorShape{{meta.hidden_size, meta.hidden_size}}, q_buf.data());
        src_tier->register_parameter(pfx + "wk", DataType::GGUF_Q8_0, TensorShape{{meta.hidden_size, meta.hidden_size}}, k_buf.data());
        src_tier->register_parameter(pfx + "wv", DataType::GGUF_Q8_0, TensorShape{{meta.hidden_size, meta.hidden_size}}, v_buf.data());
        src_tier->register_parameter(pfx + "wo", DataType::GGUF_Q8_0, TensorShape{{meta.hidden_size, meta.hidden_size}}, o_buf.data());
        src_tier->register_parameter(pfx + "ffn_gate", DataType::GGUF_Q8_0, TensorShape{{meta.intermediate_size, meta.hidden_size}}, g_buf.data());
        src_tier->register_parameter(pfx + "ffn_up", DataType::GGUF_Q8_0, TensorShape{{meta.intermediate_size, meta.hidden_size}}, u_buf.data());
        src_tier->register_parameter(pfx + "ffn_down", DataType::GGUF_Q8_0, TensorShape{{meta.hidden_size, meta.intermediate_size}}, d_buf.data());
    }

    TensorParallelEngine tp1(make_tp_cfg(1), meta, 32, src_tier);
    TensorParallelEngine tp2(make_tp_cfg(2), meta, 32, src_tier);
    TensorParallelEngine tp4(make_tp_cfg(4), meta, 32, src_tier);
    NEXUS_CHECK(tp1.is_valid() && tp2.is_valid() && tp4.is_valid());

    NEXUS_CHECK(tp2.rank_context(0).tier_mgr->get_tensor_view("layers.0.wo")->dtype == DataType::GGUF_Q8_0);
    NEXUS_CHECK(tp4.rank_context(0).tier_mgr->get_tensor_view("layers.0.wo")->dtype == DataType::GGUF_Q8_0);

    std::vector<int32_t> prompt = { 4, 15, 29, 51 };
    auto b1 = tp1.allocate_blocks(2);
    auto b2 = tp2.allocate_blocks(2);
    auto b4 = tp4.allocate_blocks(2);

    auto l1 = tp1.forward_sequence_logits(prompt, b1);
    auto l2 = tp2.forward_sequence_logits(prompt, b2);
    auto l4 = tp4.forward_sequence_logits(prompt, b4);

    NEXUS_CHECK(max_abs_diff(l1, l2) < 1e-4f);
    NEXUS_CHECK(max_abs_diff(l1, l4) < 1e-4f);

    tp1.release_blocks(b1);
    tp2.release_blocks(b2);
    tp4.release_blocks(b4);
    std::cout << "  [OK] Test 4: Quantized GGUF_Q8_0 & FP16 sharding TP=2/TP=4 parity verified" << std::endl;
}

static void test_c_abi_integration() {
    NEXUS_CHECK(nexus_verify_tensor_parallel(2) == 0);
    NEXUS_CHECK(nexus_verify_tensor_parallel(4) == 0);

    NexusEngineHandle eng = nexus_create_engine(16ULL * 1024 * 1024, 32ULL * 1024 * 1024, 64);
    NEXUS_CHECK(eng != nullptr);

    std::vector<int32_t> prompt = { 7, 21, 99, 250 };
    int32_t single_tok = nexus_forward_sequence(eng, prompt.data(), prompt.size(), 0.0f);

    NEXUS_CHECK(nexus_enable_tensor_parallel(eng, 2, "auto") == 0);
    int32_t tp2_tok = nexus_forward_sequence(eng, prompt.data(), prompt.size(), 0.0f);
    NEXUS_CHECK(tp2_tok == single_tok);

    NexusTPStats st{};
    nexus_get_tp_stats(eng, &st);
    NEXUS_CHECK(st.enabled == 1);
    NEXUS_CHECK(st.tp_size == 2);
    NEXUS_CHECK(st.total_allreduce_calls == 2 * 4 * prompt.size());

    NEXUS_CHECK(nexus_submit_request(eng, "req_tp_0", prompt.data(), prompt.size(), 4) == 0);
    int32_t out_toks[8] = {0};
    int32_t n = nexus_step_continuous_batch(eng, nullptr, out_toks, 8);
    NEXUS_CHECK(n == 1 && out_toks[0] == single_tok);
    n = nexus_step_continuous_batch(eng, nullptr, out_toks, 8);
    NEXUS_CHECK(n == 1);
    NEXUS_CHECK(nexus_abort_request(eng, "req_tp_0") == 0);

    NEXUS_CHECK(nexus_enable_tensor_parallel(eng, 3, "auto") != 0);

    nexus_destroy_engine(eng);
    std::cout << "  [OK] Test 5: C ABI lifecycle, continuous batching, and TP verification passed" << std::endl;
}

int main() {
    std::cout << "[Test] NexusLLM Multi-GPU Tensor Parallelism Suite..." << std::endl;
    test_tp1_vs_forward_executor();
    test_tp2_and_tp4_logit_parity_and_memory();
    test_gqa_replication_and_uneven_partition();
    test_quantized_sharding_from_tier_manager();
    test_c_abi_integration();
    std::cout << "[PASS] All Tensor Parallelism tests passed!" << std::endl;
    return 0;
}
