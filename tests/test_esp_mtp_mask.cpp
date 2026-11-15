#include "transformer_engine.hpp"
#include "memory_tier.hpp"
#include "paged_cache.hpp"
#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <cstring>
#include <iomanip>
#include <algorithm>

namespace nexus {
class EspMtpMaskTest {
public:
    static std::vector<float> compute_mask_token(
        const TransformerEngine& engine,
        const std::vector<float>& logits,
        size_t top_k,
        float temperature) {
        return engine.compute_mask_token(logits, top_k, temperature);
    }
};
} // namespace nexus

using namespace nexus;

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    std::cout << "================================================================================\n";
    std::cout << "[Validation Gate Step 2] ESP-MTP Mask-Token Synthesis Validation\n";
    std::cout << "================================================================================\n";

    constexpr size_t VOCAB_SIZE = 1000;
    constexpr size_t HIDDEN_SIZE = 256;

    nexus::ModelMetadata meta;
    meta.vocab_size = VOCAB_SIZE;
    meta.hidden_size = HIDDEN_SIZE;
    meta.num_hidden_layers = 2;
    meta.num_attention_heads = 4;
    meta.num_key_value_heads = 4;

    auto tier_mgr = std::make_shared<nexus::MemoryTierManager>(256 * 1024 * 1024, 1024 * 1024 * 1024);
    auto kv_mgr = std::make_shared<nexus::PagedKVCacheManager>(64, 2, 4, 64);
    nexus::TransformerEngine engine(tier_mgr, kv_mgr, meta);

    // Verify engine dimensions
    assert(engine.get_vocab_size() == VOCAB_SIZE);
    assert(engine.get_hidden_size() == HIDDEN_SIZE);

    // Populate deterministic known embedding rows in default_embed_table_
    std::vector<float>& embed_table = engine.get_default_embed_table();
    embed_table.resize(VOCAB_SIZE * HIDDEN_SIZE);
    for (size_t t = 0; t < VOCAB_SIZE; ++t) {
        for (size_t d = 0; d < HIDDEN_SIZE; ++d) {
            embed_table[t * HIDDEN_SIZE + d] = static_cast<float>(t + 1) * 0.05f + static_cast<float>(d % 8) * 0.01f;
        }
    }

    // Base logits: token 0 = 10, token 1 = 9, token 2 = 8, ..., descending (10, 9, 8, ...)
    std::vector<float> logits(VOCAB_SIZE, 0.0f);
    for (size_t i = 0; i < VOCAB_SIZE; ++i) {
        logits[i] = 10.0f - static_cast<float>(i);
    }

    // =========================================================================
    // Gate 1: Correctness vs Hand-Computed Softmax Weighted Sum (tol <= 1e-5)
    // =========================================================================
    std::cout << "[Test 1] Correctness: verifying mask against hand-computed softmax weighted sum...\n";
    constexpr size_t K1 = 3;
    constexpr float TEMP1 = 1.0f;

    // Hand calculation for top-3 (tokens 0, 1, 2 with logits 10, 9, 8):
    // max_l = 10.0
    // diffs: 0.0, -1.0, -2.0
    // exp: e0 = 1.0, e1 = exp(-1.0) = 0.36787944117, e2 = exp(-2.0) = 0.13533528323
    // sum = 1.5032147244
    // w0 = 0.66524095577, w1 = 0.24472847118, w2 = 0.09003057304
    double e0 = 1.0;
    double e1 = std::exp(-1.0);
    double e2 = std::exp(-2.0);
    double sum_e = e0 + e1 + e2;
    float w0 = static_cast<float>(e0 / sum_e);
    float w1 = static_cast<float>(e1 / sum_e);
    float w2 = static_cast<float>(e2 / sum_e);

    std::vector<float> expected_mask(HIDDEN_SIZE, 0.0f);
    for (size_t d = 0; d < HIDDEN_SIZE; ++d) {
        float r0 = embed_table[0 * HIDDEN_SIZE + d];
        float r1 = embed_table[1 * HIDDEN_SIZE + d];
        float r2 = embed_table[2 * HIDDEN_SIZE + d];
        expected_mask[d] = w0 * r0 + w1 * r1 + w2 * r2;
    }

    std::vector<float> actual_mask1 = EspMtpMaskTest::compute_mask_token(engine, logits, K1, TEMP1);
    assert(actual_mask1.size() == HIDDEN_SIZE);

    float max_abs_error = 0.0f;
    for (size_t d = 0; d < HIDDEN_SIZE; ++d) {
        float err = std::fabs(actual_mask1[d] - expected_mask[d]);
        if (err > max_abs_error) max_abs_error = err;
    }

    std::cout << "         Max absolute error vs hand-computed sum: " 
              << std::scientific << std::setprecision(6) << max_abs_error << "\n";
    if (max_abs_error > 1e-5f) {
        std::cerr << "[FAIL] Test 1 failed: error " << max_abs_error << " exceeds 1e-5 tolerance!\n";
        return 1;
    }
    std::cout << "         [PASS] Gate 1 passed (error <= 1e-5).\n";

    // =========================================================================
    // Gate 2: Temperature Edge Cases (temp=1e-6 collapses to argmax, temp=100 near-uniform)
    // =========================================================================
    std::cout << "[Test 2] Temperature edge cases: temp=1e-6 and temp=100...\n";

    // Case 2A: temp = 1e-6f (and temp = 0.0f) collapses to argmax row exactly
    std::vector<float> mask_greedy = EspMtpMaskTest::compute_mask_token(engine, logits, 10, 1e-6f);
    std::vector<float> mask_zero_temp = EspMtpMaskTest::compute_mask_token(engine, logits, 10, 0.0f);
    assert(mask_greedy.size() == HIDDEN_SIZE);
    assert(mask_zero_temp.size() == HIDDEN_SIZE);

    float greedy_err = 0.0f;
    for (size_t d = 0; d < HIDDEN_SIZE; ++d) {
        float expected_val = embed_table[0 * HIDDEN_SIZE + d]; // token 0 is argmax
        float err = std::fabs(mask_greedy[d] - expected_val);
        if (err > greedy_err) greedy_err = err;
        assert(mask_zero_temp[d] == mask_greedy[d]);
    }
    std::cout << "         Greedy collapse error (temp=1e-6): " << greedy_err << "\n";
    if (greedy_err > 1e-6f) {
        std::cerr << "[FAIL] Test 2A failed: greedy mask does not collapse to argmax row!\n";
        return 2;
    }

    // Case 2B: temp = 100.0f produces near-uniform weights (max weight - min weight < 0.01)
    // To measure weight spread directly, set top 10 rows of embed_table to standard basis vectors
    for (size_t t = 0; t < 10; ++t) {
        for (size_t d = 0; d < HIDDEN_SIZE; ++d) {
            embed_table[t * HIDDEN_SIZE + d] = (t == d) ? 1.0f : 0.0f;
        }
    }
    std::vector<float> mask_hot = EspMtpMaskTest::compute_mask_token(engine, logits, 10, 100.0f);
    float max_w = mask_hot[0]; // token 0 has highest logit
    float min_w = mask_hot[9]; // token 9 has lowest logit among top 10
    float weight_diff = max_w - min_w;
    std::cout << "         High-temp weight spread (max_w - min_w): " << std::fixed << std::setprecision(5) << weight_diff 
              << " (max_w=" << max_w << ", min_w=" << min_w << ")\n";
    if (weight_diff >= 0.01f) {
        std::cerr << "[FAIL] Test 2B failed: high-temperature weights spread " << weight_diff << " >= 0.01!\n";
        return 3;
    }
    std::cout << "         [PASS] Gate 2 passed.\n";

    // Restore standard embeddings for subsequent tests
    for (size_t t = 0; t < VOCAB_SIZE; ++t) {
        for (size_t d = 0; d < HIDDEN_SIZE; ++d) {
            embed_table[t * HIDDEN_SIZE + d] = static_cast<float>(t + 1) * 0.05f + static_cast<float>(d % 8) * 0.01f;
        }
    }

    // =========================================================================
    // Gate 3: top_k Clamping (top_k=0 -> argmax; top_k=10000 -> full vocab safe)
    // =========================================================================
    std::cout << "[Test 3] top_k clamping (top_k=0 and top_k=10000)...\n";
    std::vector<float> mask_k0 = EspMtpMaskTest::compute_mask_token(engine, logits, 0, 1.0f);
    assert(mask_k0.size() == HIDDEN_SIZE);
    float k0_err = 0.0f;
    for (size_t d = 0; d < HIDDEN_SIZE; ++d) {
        float err = std::fabs(mask_k0[d] - embed_table[0 * HIDDEN_SIZE + d]);
        if (err > k0_err) k0_err = err;
    }
    if (k0_err > 1e-6f) {
        std::cerr << "[FAIL] Test 3A failed: top_k=0 did not clamp to argmax row!\n";
        return 4;
    }

    // Clamping to top_k = 10000 (> vocab_size)
    std::vector<float> mask_k_huge = EspMtpMaskTest::compute_mask_token(engine, logits, 10000, 1.0f);
    assert(mask_k_huge.size() == HIDDEN_SIZE);
    for (size_t d = 0; d < HIDDEN_SIZE; ++d) {
        assert(!std::isnan(mask_k_huge[d]));
        assert(!std::isinf(mask_k_huge[d]));
    }
    std::cout << "         [PASS] Gate 3 passed.\n";

    // =========================================================================
    // Gate 4: Purity (calling twice with identical inputs gives bit-identical masks)
    // =========================================================================
    std::cout << "[Test 4] Purity: verifying bit-identical output across successive invocations...\n";
    std::vector<float> run1 = EspMtpMaskTest::compute_mask_token(engine, logits, 15, 0.7f);
    std::vector<float> run2 = EspMtpMaskTest::compute_mask_token(engine, logits, 15, 0.7f);
    assert(run1.size() == HIDDEN_SIZE);
    assert(run2.size() == HIDDEN_SIZE);

    int cmp_res = std::memcmp(run1.data(), run2.data(), HIDDEN_SIZE * sizeof(float));
    if (cmp_res != 0) {
        std::cerr << "[FAIL] Test 4 failed: successive calls produced non-identical masks!\n";
        return 5;
    }
    std::cout << "         [PASS] Gate 4 passed (exact bit-identical match).\n";

    std::cout << "--------------------------------------------------------------------------------\n";
    std::cout << "[SUCCESS] ALL STEP 2 VALIDATION GATES MET AND VERIFIED!\n";
    std::cout << "--------------------------------------------------------------------------------\n";
    return 0;
}
