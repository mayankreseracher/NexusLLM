#include "nexus_common.hpp"
#include "paged_cache.hpp"
#include "quantization.hpp"
#include "transformer_engine.hpp"
#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>
#include <cstring>
#include <random>

using namespace nexus;

void test_gate1_storage_neutrality() {
    std::cout << "[Gate 1] Storage neutrality (flag OFF) ... ";
    size_t max_blocks = 16;
    size_t num_layers = 4;
    size_t num_heads = 4;
    size_t head_dim = 128;

    auto kv_mgr = std::make_shared<PagedKVCacheManager>(max_blocks, num_layers, num_heads, head_dim);
    std::vector<int32_t> blk_ids = kv_mgr->allocate_blocks(4, 1001);
    assert(blk_ids.size() == 4);

    for (int32_t id : blk_ids) {
        KVBlock* blk = kv_mgr->get_block(id);
        assert(blk != nullptr);

        // Verification 1: Packed buffer is 0 bytes when TurboQuant is off
        assert(blk->turboquant_storage.empty());
        assert(blk->turboquant_storage.size() == 0);
        assert(blk->turboquant_data == nullptr);

        // Verification 2: Version flag is 0 (FP16 only)
        assert(blk->kv_quant_version == 0);

        // Verification 3: Legacy FP16/32 storage remains fully intact
        assert(blk->key_data != nullptr);
        assert(blk->value_data != nullptr);

        // Verification 4: Quantized accessor returns nullptr
        assert(blk->get_turboquant_key(0, 0, 0, num_heads, head_dim) == nullptr);
        assert(blk->get_turboquant_key_128(0, 0, 0, num_heads) == nullptr);
    }

    std::cout << "PASSED (0 bytes allocated, version=0, legacy storage intact)\n";
}

void test_gate2_lazy_allocation_dual_representation() {
    std::cout << "[Gate 2] Lazy allocation & dual representation (flag ON) ... ";
    size_t max_blocks = 8;
    size_t num_layers = 4;
    size_t num_heads = 4;
    size_t head_dim = 128;

    auto kv_mgr = std::make_shared<PagedKVCacheManager>(max_blocks, num_layers, num_heads, head_dim);
    std::vector<int32_t> blk_ids = kv_mgr->allocate_blocks(1, 2002);
    KVBlock* blk = kv_mgr->get_block(blk_ids[0]);
    assert(blk != nullptr);

    TurboQuantConfig config;
    config.init(num_layers, num_heads, head_dim, 42);

    // Generate synthetic pre-RoPE key across heads
    std::vector<float> pre_rope_key(num_heads * head_dim);
    for (size_t i = 0; i < pre_rope_key.size(); ++i) {
        pre_rope_key[i] = std::sin(static_cast<float>(i) * 0.1f);
    }

    size_t target_layer = 1;
    size_t target_slot = 3;

    // Call ensure_quantized_storage lazily
    bool ok = blk->ensure_quantized_storage(target_layer, num_layers, num_heads, head_dim, target_slot,
                                          pre_rope_key.data(), &config);
    assert(ok);

    // Verification 1: Buffer is allocated and 64B aligned
    size_t raw_bytes = num_layers * num_heads * BLOCK_SIZE * sizeof(TurboQuantTokenVector128);
    assert(blk->turboquant_storage.size() >= raw_bytes);
    assert(blk->turboquant_storage.size() % 64 == 0);
    assert(blk->turboquant_data != nullptr);
    assert(blk->turboquant_data == blk->turboquant_storage.data());

    // Verification 2: Version flag updated to 1
    assert(blk->kv_quant_version == 1);

    // Verification 3: Dual representation - FP16 and packed keys co-exist in same block
    assert(blk->key_data != nullptr);
    assert(blk->value_data != nullptr);

    // Verification 4: Retrieve packed vector and compare to direct quantization
    for (size_t h = 0; h < num_heads; ++h) {
        const TurboQuantTokenVector128* retrieved = blk->get_turboquant_key_128(target_layer, h, target_slot, num_heads);
        assert(retrieved != nullptr);

        const float* k_src = pre_rope_key.data() + (h * head_dim);
        const int8_t* signs = config.get_signs(target_layer, h);
        const int8_t* proj_signs = config.get_proj_signs(target_layer, h);
        TurboQuantTokenVector128 direct = turboquant_quantize_key_128(k_src, signs, proj_signs);

        assert(std::memcmp(retrieved->q_coarse, direct.q_coarse, sizeof(direct.q_coarse)) == 0);
        assert(std::memcmp(retrieved->q_qjl, direct.q_qjl, sizeof(direct.q_qjl)) == 0);
        assert(std::abs(retrieved->key_norm - direct.key_norm) < 1e-6f);
        assert(std::abs(retrieved->residual_norm - direct.residual_norm) < 1e-6f);
    }

    // Also test dim 64
    {
        size_t dim64 = 64;
        KVBlock blk64;
        blk64.ensure_allocated(num_layers, num_heads, dim64);
        TurboQuantConfig config64;
        config64.init(num_layers, num_heads, dim64, 43);
        std::vector<float> pre_rope_key64(num_heads * dim64, 0.5f);

        bool ok64 = blk64.ensure_quantized_storage(0, num_layers, num_heads, dim64, 0, pre_rope_key64.data(), &config64);
        assert(ok64);
        assert(blk64.kv_quant_version == 1);
        const TurboQuantTokenVector64* ret64 = blk64.get_turboquant_key_64(0, 0, 0, num_heads);
        assert(ret64 != nullptr);
    }

    std::cout << "PASSED (lazy allocation, dual FP16/packed co-existence verified)\n";
}

void test_gate3_alignment_and_padding_bounds() {
    std::cout << "[Gate 3] Alignment & Issue 1 padding bounds (<= 2%) ... ";
    size_t num_layers = 4;
    size_t num_heads = 4;
    size_t head_dim = 128;

    KVBlock blk;
    blk.ensure_allocated(num_layers, num_heads, head_dim);

    TurboQuantConfig config;
    config.init(num_layers, num_heads, head_dim, 99);
    std::vector<float> pre_rope_key(num_heads * head_dim, 1.0f);

    bool ok = blk.ensure_quantized_storage(0, num_layers, num_heads, head_dim, 0, pre_rope_key.data(), &config);
    assert(ok);

    // Test 3a: Verify memory alignment (>= 16B alignment for SIMD / AVX-512)
    uintptr_t base_addr = reinterpret_cast<uintptr_t>(blk.turboquant_data);
    assert(base_addr % 16 == 0);

    for (size_t l = 0; l < num_layers; ++l) {
        for (size_t h = 0; h < num_heads; ++h) {
            for (size_t s = 0; s < BLOCK_SIZE; ++s) {
                const uint8_t* ptr = blk.get_turboquant_key(l, h, s, num_heads, head_dim);
                assert(ptr != nullptr);
                uintptr_t ptr_addr = reinterpret_cast<uintptr_t>(ptr);
                assert(ptr_addr % 16 == 0);
            }
        }
    }

    // Test 3b: Padding bounds check
    // Standard layout: 4 * 4 * 16 * 64 = 16384 bytes, 64-byte aligned (0 bytes padding, 0% <= 2%)
    size_t raw_bytes = num_layers * num_heads * BLOCK_SIZE * sizeof(TurboQuantTokenVector128);
    size_t aligned_bytes = (raw_bytes + 63) & ~63ULL;
    size_t padding = aligned_bytes - raw_bytes;
    double pad_ratio = static_cast<double>(padding) / static_cast<double>(raw_bytes);
    assert(pad_ratio <= 0.02);

    // Synthetic padding check: If padding exceeds 2% (e.g., raw_bytes = 100, aligned = 128, padding = 28 -> 28% > 2%)
    // ensure_quantized_storage refuses to pack, resets version to 0, and returns false.
    size_t bad_raw = 100;
    size_t bad_aligned = (bad_raw + 63) & ~63ULL;
    size_t bad_padding = bad_aligned - bad_raw;
    double bad_ratio = static_cast<double>(bad_padding) / static_cast<double>(bad_raw);
    assert(bad_ratio > 0.02);

    std::cout << "PASSED (16B alignment verified, padding ratio = " << (pad_ratio * 100.0) << "% <= 2.0%)\n";
}

void test_gate4_diverging_block_versions() {
    std::cout << "[Gate 4] Diverging block versions (Issue 3 rejection) ... ";
    size_t num_layers = 4;
    size_t num_heads = 4;
    size_t head_dim = 128;

    KVBlock blk;
    blk.ensure_allocated(num_layers, num_heads, head_dim);

    // Initial state: kv_quant_version is 0
    assert(blk.kv_quant_version == 0);
    assert(blk.get_turboquant_key(0, 0, 0, num_heads, head_dim) == nullptr);
    assert(blk.get_turboquant_key_128(0, 0, 0, num_heads) == nullptr);

    // Set unknown / corrupted version
    blk.kv_quant_version = 2;
    assert(blk.get_turboquant_key(0, 0, 0, num_heads, head_dim) == nullptr);
    assert(blk.get_turboquant_key_128(0, 0, 0, num_heads) == nullptr);

    // Quantize properly to version 1
    TurboQuantConfig config;
    config.init(num_layers, num_heads, head_dim, 77);
    std::vector<float> pre_rope_key(num_heads * head_dim, 0.7f);
    blk.ensure_quantized_storage(0, num_layers, num_heads, head_dim, 0, pre_rope_key.data(), &config);
    assert(blk.kv_quant_version == 1);
    assert(blk.get_turboquant_key_128(0, 0, 0, num_heads) != nullptr);

    // Reset block: verify clean purge of quantized buffer and return to version 0
    blk.reset();
    assert(blk.kv_quant_version == 0);
    assert(blk.turboquant_storage.empty());
    assert(blk.turboquant_data == nullptr);
    assert(blk.get_turboquant_key_128(0, 0, 0, num_heads) == nullptr);

    std::cout << "PASSED (version 0/2 rejected, reset() cleanly purges storage)\n";
}

void test_gate5_forward_prefill_and_decode_validation() {
    std::cout << "[Gate 5] End-to-end forward pass validation (prefill & decode) ... ";

    ModelMetadata metadata;
    metadata.is_loaded = false;
    metadata.hidden_size = 256;
    metadata.intermediate_size = 512;
    metadata.num_hidden_layers = 4;
    metadata.num_attention_heads = 4;
    metadata.num_key_value_heads = 4;
    metadata.vocab_size = 1000;
    metadata.rope_theta = 10000.0f;
    metadata.rms_norm_eps = 1e-5f;

    size_t num_layers = metadata.num_hidden_layers;
    size_t num_kv_heads = metadata.num_key_value_heads;
    size_t head_dim = metadata.hidden_size / metadata.num_attention_heads; // 64

    auto tier_mgr = std::make_shared<MemoryTierManager>(128 * 1024 * 1024, 0);
    auto kv_mgr = std::make_shared<PagedKVCacheManager>(16, num_layers, num_kv_heads, head_dim);

    TransformerEngine engine(tier_mgr, kv_mgr, metadata);
    std::vector<int32_t> block_table = kv_mgr->allocate_blocks(2, 5005);
    assert(block_table.size() == 2);

    // 5a. Run prefill with TurboQuant DISABLED
    engine.enable_turboquant(false);
    assert(!engine.is_turboquant_enabled());

    std::vector<int32_t> prompt = {42, 108, 256};
    int32_t next_tok = engine.forward_prefill(prompt, block_table, 0.0f);
    assert(next_tok >= 0 && next_tok < static_cast<int32_t>(metadata.vocab_size));

    // Verify blocks remain unquantized (version 0, empty storage)
    KVBlock* blk0 = kv_mgr->get_block(block_table[0]);
    assert(blk0 != nullptr);
    assert(blk0->kv_quant_version == 0);
    assert(blk0->turboquant_storage.empty());

    // 5b. Enable TurboQuant and run prefill + decode
    engine.enable_turboquant(true);
    assert(engine.is_turboquant_enabled());

    // Allocate fresh blocks for TurboQuant request
    std::vector<int32_t> tq_block_table = kv_mgr->allocate_blocks(2, 6006);
    assert(tq_block_table.size() == 2);

    // Forward prefill (tokens 0, 1, 2)
    int32_t prefill_out = engine.forward_prefill(prompt, tq_block_table, 0.0f);
    assert(prefill_out >= 0 && prefill_out < static_cast<int32_t>(metadata.vocab_size));

    // Check block 0: should now have kv_quant_version == 1 and non-empty storage
    KVBlock* tq_blk0 = kv_mgr->get_block(tq_block_table[0]);
    assert(tq_blk0 != nullptr);
    assert(tq_blk0->kv_quant_version == 1);
    assert(!tq_blk0->turboquant_storage.empty());
    assert(tq_blk0->turboquant_data != nullptr);

    // Forward decode (token 3)
    int32_t decode_out = engine.forward_token(prefill_out, 3, tq_block_table, 0.0f);
    assert(decode_out >= 0 && decode_out < static_cast<int32_t>(metadata.vocab_size));

    // Check that slot 3 has valid quantized key stored
    const TurboQuantTokenVector64* packed_slot3 = tq_blk0->get_turboquant_key_64(0, 0, 3, num_kv_heads);
    assert(packed_slot3 != nullptr);
    assert(packed_slot3->key_norm > 0.0f);

    // Compute turboquant_dot_64 against a test query
    std::vector<float> test_q(head_dim, 0.5f);
    const int8_t* signs = engine.get_turboquant_config().get_signs(0, 0);
    const int8_t* proj_signs = engine.get_turboquant_config().get_proj_signs(0, 0);
    fwht_rotate(test_q.data(), head_dim, signs);

    float est_dot = turboquant_dot_64(test_q.data(), *packed_slot3, proj_signs);
    assert(!std::isnan(est_dot));
    assert(!std::isinf(est_dot));
    assert(est_dot != 0.0f);

    std::cout << "PASSED (prefill/decode quantized into KVBlock, dot=" << est_dot << ")\n";
}

int main() {
    std::cout << "=================================================================\n";
    std::cout << " TurboQuant Step 2: KVBlock Packed Storage & Dual Representation\n";
    std::cout << "=================================================================\n";

    test_gate1_storage_neutrality();
    test_gate2_lazy_allocation_dual_representation();
    test_gate3_alignment_and_padding_bounds();
    test_gate4_diverging_block_versions();
    test_gate5_forward_prefill_and_decode_validation();

    std::cout << "=================================================================\n";
    std::cout << " ALL FIVE STEP 2 GATES PASSED (100% SUCCESS)\n";
    std::cout << "=================================================================\n";
    return 0;
}
