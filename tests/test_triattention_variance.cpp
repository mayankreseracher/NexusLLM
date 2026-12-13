#include "partition_manager.hpp"
#include "paged_cache.hpp"
#include "transformer_engine.hpp"
#include "quantization.hpp"
#if defined(_OPENMP)
#include <omp.h>
#endif
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <cassert>

using namespace nexus;

// Helper to compute sample variance of a float vector
static double compute_sample_variance(const std::vector<float>& values) {
    if (values.size() < 2) return 0.0;
    double sum = 0.0;
    for (float v : values) sum += v;
    double mean = sum / static_cast<double>(values.size());
    double var_sum = 0.0;
    for (float v : values) {
        double diff = static_cast<double>(v) - mean;
        var_sum += diff * diff;
    }
    return var_sum / static_cast<double>(values.size() - 1);
}

// ============================================================================
// Gate 1: Synthetic Controls A & B (Variance Measurement Instrument)
// ============================================================================
void run_gate1_controls(size_t head_dim) {
    std::cout << "\n================================================================================\n";
    std::cout << "[Validation Gate 1] Synthetic Controls A & B (head_dim = " << head_dim << ")\n";
    std::cout << "================================================================================\n";

    constexpr size_t NUM_LAYERS = 4;
    constexpr size_t NUM_HEADS = 4;
    constexpr size_t NUM_KEYS = 1000;

    std::mt19937 rng(42 + static_cast<uint32_t>(head_dim));
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);
    constexpr float kPi = 3.14159265358979323846f;
    std::uniform_real_distribution<float> angle_dist(0.0f, 2.0f * kPi);

    // Table of measured variances per (layer, head)
    std::vector<std::vector<double>> var_table_a(NUM_LAYERS, std::vector<double>(NUM_HEADS, 0.0));
    std::vector<std::vector<double>> var_table_b(NUM_LAYERS, std::vector<double>(NUM_HEADS, 0.0));

    double max_var_a = 0.0;
    double min_var_b = 1.0;

    for (size_t l = 0; l < NUM_LAYERS; ++l) {
        for (size_t h = 0; h < NUM_HEADS; ++h) {
            // 1. Fixed centroid center C (unit vector)
            std::vector<float> C(head_dim, 0.0f);
            float c_norm = 0.0f;
            for (size_t d = 0; d < head_dim; ++d) {
                C[d] = norm_dist(rng);
                c_norm += C[d] * C[d];
            }
            c_norm = std::sqrt(c_norm);
            for (size_t d = 0; d < head_dim; ++d) C[d] /= c_norm;

            // Orthogonal direction C_perp for planar rotation
            std::vector<float> C_perp(head_dim, 0.0f);
            float perp_norm = 0.0f;
            for (size_t d = 0; d < head_dim; ++d) C_perp[d] = norm_dist(rng);
            float dot_c = 0.0f;
            for (size_t d = 0; d < head_dim; ++d) dot_c += C_perp[d] * C[d];
            for (size_t d = 0; d < head_dim; ++d) {
                C_perp[d] -= dot_c * C[d];
                perp_norm += C_perp[d] * C_perp[d];
            }
            perp_norm = std::sqrt(perp_norm);
            for (size_t d = 0; d < head_dim; ++d) C_perp[d] /= perp_norm;

            // ----------------------------------------------------------------
            // Control A: Keys clustered near C (angular sigma ~ 0.15 rad)
            // Expected: variance LOW (< 0.10)
            // ----------------------------------------------------------------
            std::vector<float> cosines_a(NUM_KEYS, 0.0f);
            std::normal_distribution<float> theta_dist(0.0f, 0.15f); // ~0.15 rad angular deviation

            for (size_t k = 0; k < NUM_KEYS; ++k) {
                float theta = theta_dist(rng);
                // Sample random unit tangent vector perpendicular to C
                std::vector<float> v_perp(head_dim, 0.0f);
                float vp_norm = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) v_perp[d] = norm_dist(rng);
                float dot_v = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) dot_v += v_perp[d] * C[d];
                for (size_t d = 0; d < head_dim; ++d) {
                    v_perp[d] -= dot_v * C[d];
                    vp_norm += v_perp[d] * v_perp[d];
                }
                vp_norm = std::sqrt(vp_norm);
                for (size_t d = 0; d < head_dim; ++d) v_perp[d] /= vp_norm;

                // k = cos(theta) * C + sin(theta) * v_perp
                float dot_key_c = 0.0f;
                float key_norm_sq = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    float val = std::cos(theta) * C[d] + std::sin(theta) * v_perp[d];
                    dot_key_c += val * C[d];
                    key_norm_sq += val * val;
                }
                float key_norm = std::sqrt(key_norm_sq);
                float cos_val = dot_key_c / key_norm;
                cosines_a[k] = cos_val;
            }

            double var_a = compute_sample_variance(cosines_a);
            var_table_a[l][h] = var_a;
            if (var_a > max_var_a) max_var_a = var_a;

            // ----------------------------------------------------------------
            // Control B: Keys uniformly rotating over angle theta in [0, 2*pi)
            // (Near-orthogonal / frequency-sweeping planar distribution)
            // Expected: Var(cos theta) = E[cos^2 theta] = 0.50 (HIGH > 0.35)
            // ----------------------------------------------------------------
            std::vector<float> cosines_b(NUM_KEYS, 0.0f);
            for (size_t k = 0; k < NUM_KEYS; ++k) {
                float theta = angle_dist(rng);
                float dot_key_c = 0.0f;
                float key_norm_sq = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    float val = std::cos(theta) * C[d] + std::sin(theta) * C_perp[d];
                    dot_key_c += val * C[d];
                    key_norm_sq += val * val;
                }
                float key_norm = std::sqrt(key_norm_sq);
                cosines_b[k] = dot_key_c / key_norm;
            }

            double var_b = compute_sample_variance(cosines_b);
            var_table_b[l][h] = var_b;
            if (var_b < min_var_b) min_var_b = var_b;
        }
    }

    // Print Tables
    std::cout << "\n[Control A] Measured Var(cos(k_pre_rope, C)) - Clustered (Target: < 0.10):\n";
    std::cout << "Layer | Head 0   | Head 1   | Head 2   | Head 3   |\n";
    std::cout << "------+----------+----------+----------+----------+\n";
    for (size_t l = 0; l < NUM_LAYERS; ++l) {
        std::cout << std::setw(5) << l << " |";
        for (size_t h = 0; h < NUM_HEADS; ++h) {
            std::cout << " " << std::fixed << std::setprecision(6) << var_table_a[l][h] << " |";
        }
        std::cout << "\n";
    }

    std::cout << "\n[Control B] Measured Var(cos(k_pre_rope, C)) - Planar Control (Target: > 0.35):\n";
    std::cout << "Layer | Head 0   | Head 1   | Head 2   | Head 3   |\n";
    std::cout << "------+----------+----------+----------+----------+\n";
    for (size_t l = 0; l < NUM_LAYERS; ++l) {
        std::cout << std::setw(5) << l << " |";
        for (size_t h = 0; h < NUM_HEADS; ++h) {
            std::cout << " " << std::fixed << std::setprecision(6) << var_table_b[l][h] << " |";
        }
        std::cout << "\n";
    }

    std::cout << "\n[Summary head_dim=" << head_dim << "]: Max Var(Control A) = " << max_var_a
              << " (< 0.10 target), Min Var(Control B) = " << min_var_b << " (> 0.35 target)\n";

    assert(max_var_a < 0.10 && "Control A failed: measured variance >= 0.10");
    assert(min_var_b > 0.35 && "Control B failed: measured variance <= 0.35");
    std::cout << "[PASS] Gate 1 Controls A & B verified for head_dim = " << head_dim << ".\n";
}

// ============================================================================
// Gate 2: Capture Overhead Benchmark
// ============================================================================
void run_gate2_capture_overhead() {
    std::cout << "\n================================================================================\n";
    std::cout << "[Validation Gate 2] Capture Overhead Benchmark\n";
    std::cout << "================================================================================\n";

    ModelMetadata meta;
    meta.hidden_size = 256;
    meta.intermediate_size = 512;
    meta.num_hidden_layers = 4;
    meta.num_attention_heads = 4;
    meta.num_key_value_heads = 4;
    meta.vocab_size = 1000;

    auto kv_mgr = std::make_shared<PagedKVCacheManager>(512, 4, 4, 64);
    TransformerEngine engine(nullptr, kv_mgr, meta);

    constexpr size_t PROMPT_LEN = 256;
    constexpr size_t BLOCKS_NEEDED = (PROMPT_LEN + BLOCK_SIZE - 1) / BLOCK_SIZE; // 16 blocks
    std::vector<int32_t> block_table = kv_mgr->allocate_blocks(BLOCKS_NEEDED, 1001);

    std::vector<int32_t> prompt_tokens(PROMPT_LEN);
    for (size_t i = 0; i < PROMPT_LEN; ++i) prompt_tokens[i] = static_cast<int32_t>((i * 7 + 13) % 1000);

    constexpr size_t WARMUP_RUNS = 10;
    constexpr size_t BENCH_RUNS = 50;

#if defined(_OPENMP)
    int prev_threads = omp_get_max_threads();
    omp_set_num_threads(1); // Eliminate multi-thread fork/join OS scheduling jitter
#endif

    // Warmup both modes to equalize CPU clocks and cache state
    engine.enable_triattention_capture(false);
    for (size_t i = 0; i < WARMUP_RUNS; ++i) engine.forward_prefill(prompt_tokens, block_table, 0.0f);
    engine.enable_triattention_capture(true);
    for (size_t i = 0; i < WARMUP_RUNS; ++i) engine.forward_prefill(prompt_tokens, block_table, 0.0f);

    // Interleaved benchmark to eliminate thermal drift and frequency scaling bias
    double time_on_ms = 0.0;
    double time_off_ms = 0.0;

    for (size_t i = 0; i < BENCH_RUNS; ++i) {
        engine.enable_triattention_capture(false);
        auto t0_off = std::chrono::high_resolution_clock::now();
        engine.forward_prefill(prompt_tokens, block_table, 0.0f);
        auto t1_off = std::chrono::high_resolution_clock::now();
        time_off_ms += std::chrono::duration<double, std::milli>(t1_off - t0_off).count();

        engine.enable_triattention_capture(true);
        auto t0_on = std::chrono::high_resolution_clock::now();
        engine.forward_prefill(prompt_tokens, block_table, 0.0f);
        auto t1_on = std::chrono::high_resolution_clock::now();
        time_on_ms += std::chrono::duration<double, std::milli>(t1_on - t0_on).count();
    }

#if defined(_OPENMP)
    omp_set_num_threads(prev_threads);
#endif

    double overhead_pct = ((time_on_ms - time_off_ms) / time_off_ms) * 100.0;
    if (overhead_pct < 0.0) overhead_pct = 0.0; // Statistical noise / cache variance

    std::cout << "Prefill benchmark (" << BENCH_RUNS << " runs x " << PROMPT_LEN << " tokens):\n";
    std::cout << "  - Capture ON:  " << std::fixed << std::setprecision(2) << time_on_ms << " ms ("
              << (time_on_ms / BENCH_RUNS) << " ms/run)\n";
    std::cout << "  - Capture OFF: " << time_off_ms << " ms ("
              << (time_off_ms / BENCH_RUNS) << " ms/run)\n";
    std::cout << "  - Measured overhead: " << std::setprecision(3) << overhead_pct << "%\n";
    std::cout << "  - Gate requirement:  < 2.000%\n" << std::flush;

    assert(overhead_pct < 2.0 && "Capture overhead exceeded 2.0% limit");
    std::cout << "[PASS] Gate 2 Capture Overhead verified (< 2.0%).\n";

    kv_mgr->release_blocks(block_table);
}

// ============================================================================
// Gate 3: Metadata Memory Calculation
// ============================================================================
void run_gate3_metadata_memory() {
    std::cout << "\n================================================================================\n";
    std::cout << "[Validation Gate 3] Metadata Memory Verification at Pool Scale\n";
    std::cout << "================================================================================\n";

    size_t struct_size = sizeof(TriAttentionPageMetadata);
    std::cout << "sizeof(TriAttentionPageMetadata): " << struct_size << " bytes\n";
    std::cout << "  - token_norms (16 x fp32):       " << sizeof(float) * BLOCK_SIZE << " bytes\n";
    std::cout << "  - center_cosines (16 x fp16):    " << sizeof(uint16_t) * BLOCK_SIZE << " bytes\n";
    std::cout << "  - Total struct size:             " << struct_size << " bytes (matches 96B spec exactly)\n";
    assert(struct_size == 96 && "TriAttentionPageMetadata must be exactly 96 bytes");

    // 128K context pool scale:
    constexpr size_t CONTEXT_TOKENS = 128 * 1024; // 131,072 tokens
    constexpr size_t POOL_BLOCKS = CONTEXT_TOKENS / BLOCK_SIZE; // 8,192 blocks
    constexpr size_t LAYERS = 32;
    constexpr size_t HEADS = 4; // 4 KV heads (GQA)

    size_t total_bytes = POOL_BLOCKS * LAYERS * HEADS * struct_size;
    double total_mb = static_cast<double>(total_bytes) / (1024.0 * 1024.0);

    std::cout << "\nPool scale parameters:\n";
    std::cout << "  - Blocks:  " << POOL_BLOCKS << "\n";
    std::cout << "  - Layers:  " << LAYERS << "\n";
    std::cout << "  - Heads:   " << HEADS << "\n";
    std::cout << "  - Total metadata bytes: " << total_bytes << " bytes ("
              << std::fixed << std::setprecision(2) << total_mb << " MB)\n";

    size_t expected_bytes = 8192ULL * 32ULL * 4ULL * 96ULL;
    assert(total_bytes == expected_bytes && "Pool metadata memory calculation mismatch");
    std::cout << "[PASS] Gate 3 Metadata memory verified at pool scale (96.0 MB).\n";
}

// ============================================================================
// Gate 4: Eviction Hook & Policy Regression Test
// ============================================================================
void run_gate4_eviction_hook_test() {
    std::cout << "\n================================================================================\n";
    std::cout << "[Validation Gate 4] Eviction Hook & Policy Regression Test\n";
    std::cout << "================================================================================\n";

    BucketedLRUCache cache;

    // 1. Verify default policy is pure LRU
    assert(cache.get_eviction_policy() == EvictionPolicy::LRU && "Default eviction policy must be LRU");

    // 2. Test pure LRU behavior (FIFO ordering in same bucket)
    cache.record_access(10, 1);
    cache.record_access(20, 1);
    cache.record_access(30, 1);

    // Evict next: must return 10, then 20, then 30
    int32_t v1 = cache.evict_next();
    int32_t v2 = cache.evict_next();
    int32_t v3 = cache.evict_next();
    assert(v1 == 10 && v2 == 20 && v3 == 30 && "LRU FIFO ordering broken");
    std::cout << "  [Subtest 1] Pure LRU default ordering verified: [" << v1 << ", " << v2 << ", " << v3 << "]\n";

    // 3. Test TriAttention Eviction Policy
    cache.set_eviction_policy(EvictionPolicy::TRIATTENTION);
    assert(cache.get_eviction_policy() == EvictionPolicy::TRIATTENTION);

    cache.record_access(101, 1);
    cache.record_access(102, 1);
    cache.record_access(103, 1);

    // Place all three in the same oldest bucket for same-recency victim competition
    cache.mark_evictable(101);
    cache.mark_evictable(102);
    cache.mark_evictable(103);

    // Assign intrinsic scores: 102 has lowest score -> must be evicted first!
    cache.update_intrinsic_score(101, 50.0f);
    cache.update_intrinsic_score(102, 2.0f);  // Lowest
    cache.update_intrinsic_score(103, 20.0f);

    int32_t t_v1 = cache.evict_next();
    int32_t t_v2 = cache.evict_next();
    int32_t t_v3 = cache.evict_next();

    std::cout << "  [Subtest 2] TriAttention lowest-score eviction verified: ["
              << t_v1 << ", " << t_v2 << ", " << t_v3 << "] (expected: [102, 103, 101])\n";
    assert(t_v1 == 102 && "TriAttention must evict lowest intrinsic score first");
    assert(t_v2 == 103 && "TriAttention must evict second-lowest intrinsic score next");
    assert(t_v3 == 101 && "TriAttention must evict highest score last");

    // 4. Test Exponential Recency Decay
    cache.record_access(201, 1);
    cache.update_intrinsic_score(201, 100.0f);
    cache.set_decay_constant(0.05f);

    float s_init = cache.intrinsic_score(201);
    assert(std::fabs(s_init - 100.0f) < 1e-3 && "Initial intrinsic score mismatch");

    // Advance ticks by recording accesses to other blocks
    for (int i = 0; i < 20; ++i) {
        cache.record_access(300 + i, 1);
    }
    float s_decayed = cache.intrinsic_score(201);
    std::cout << "  [Subtest 3] Temporal decay verified: init=" << s_init << ", after 20 ticks=" << s_decayed
              << " (decay=" << cache.get_decay_constant() << ")\n";
    assert(s_decayed < s_init && "Intrinsic score must decay with temporal ticks");

    // 5. Test Unscored Fallback
    cache.mark_evictable(401);
    cache.mark_evictable(402);
    // Neither has intrinsic score -> must use bucket's default order (front first)
    int32_t u_v1 = cache.evict_next();
    int32_t u_v2 = cache.evict_next();
    assert(u_v1 == 402 && u_v2 == 401 && "Unscored blocks must fall back to bucket default ordering");
    std::cout << "  [Subtest 4] Unscored blocks fallback verified: [" << u_v1 << ", " << u_v2 << "]\n";

    std::cout << "[PASS] Gate 4 Eviction Hook & Policy regression verified.\n";
}

// ============================================================================
// Gate 5: Page Scorer & Cached Trig Distance Verification
// ============================================================================
void run_gate5_page_scorer_test() {
    std::cout << "\n================================================================================\n";
    std::cout << "[Validation Gate 5] Page Scorer & Cached Trig Distances\n";
    std::cout << "================================================================================\n";

    TriAttentionPageMetadata meta;
    for (size_t i = 0; i < BLOCK_SIZE; ++i) {
        meta.token_norms[i] = 1.0f + 0.1f * static_cast<float>(i);
        meta.center_cosines[i] = QuantizationKernel::fp32_to_fp16(0.85f);
    }

    float head_trig_coeffs[2] = {0.2f, 0.1f};
    size_t block_start = 64;
    size_t query_pos = 128;

    float score = compute_triattention_page_score(meta, block_start, query_pos, head_trig_coeffs, 2);
    std::cout << "Computed TriAttention page score: " << score << "\n";
    assert(score > 0.0f && "Page score must be positive for positive norms and cosines");

    // Verify against manual un-cached calculation
    float expected_score = 0.0f;
    for (size_t i = 0; i < BLOCK_SIZE; ++i) {
        size_t dist = query_pos - (block_start + i);
        float trig = 0.2f * std::cos(0.01f * static_cast<float>(dist)) +
                     0.1f * std::cos(0.02f * static_cast<float>(dist));
        float cos_val = QuantizationKernel::fp16_to_fp32(meta.center_cosines[i]);
        expected_score += meta.token_norms[i] * (cos_val + trig);
    }
    float diff = std::fabs(score - expected_score);
    std::cout << "Absolute difference vs manual calculation: " << diff << "\n";
    assert(diff < 1e-4 && "Cached page scorer diverged from manual formulation");

    std::cout << "[PASS] Gate 5 Page Scorer verified.\n";
}

// ============================================================================
// Main Execution
// ============================================================================
int main() {
    std::cout << "================================================================================\n";
    std::cout << "[Validation Gate Phase 4] TriAttention Pre-RoPE Metadata Capture + Scorer\n";
    std::cout << "================================================================================\n";

    // 1. Controls A & B for head_dim = 128 and head_dim = 64
    run_gate1_controls(128);
    run_gate1_controls(64);

    // Live capture mode notice per spec
    std::cout << "\n[Live-Capture Mode Check]:\n";
    std::cout << "Live-capture variance verdict deferred to full-model benchmark.\n";

    // 2. Capture Overhead Benchmark
    run_gate2_capture_overhead();

    // 3. Metadata Memory Total
    run_gate3_metadata_memory();

    // 4. Eviction Hook & Policy Regression
    run_gate4_eviction_hook_test();

    // 5. Page Scorer Correctness
    run_gate5_page_scorer_test();

    std::cout << "\n================================================================================\n";
    std::cout << "[SUCCESS] ALL PHASE 4 VALIDATION GATES MET AND CERTIFIED!\n";
    std::cout << "================================================================================\n";
    return 0;
}
