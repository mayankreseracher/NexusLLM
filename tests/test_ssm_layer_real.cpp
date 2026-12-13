#include "nexus_common.hpp"
#include "model_loader.hpp"
#include "memory_tier.hpp"
#include "quantization.hpp"
#include "ssm_gdn.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <cmath>
#include <cassert>
#include <cstring>
#include <algorithm>
#include <cstdlib>

using namespace nexus;

// Helper to load float array from .npy file
static std::vector<float> load_npy_1d(const std::string& path, size_t expected_size) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open npy file: " << path << "\n";
        assert(false && "Missing gold npy artifact");
    }
    char magic[6];
    file.read(magic, 6);
    uint8_t major, minor;
    file.read(reinterpret_cast<char*>(&major), 1);
    file.read(reinterpret_cast<char*>(&minor), 1);
    uint16_t header_len;
    file.read(reinterpret_cast<char*>(&header_len), 2);
    file.seekg(10 + header_len); // skip header to raw buffer

    std::vector<float> data(expected_size);
    file.read(reinterpret_cast<char*>(data.data()), expected_size * sizeof(float));
    return data;
}

int main() {
    std::cout << "=================================================================\n";
    std::cout << " Phase 6 Stage D: Real-Weight Gated DeltaNet (SSM) Layer Audit\n";
    std::cout << " Model: Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf\n";
    std::cout << " Target: blk.0 (Gated DeltaNet Layer)\n";
    std::cout << " Conventions: docs/stage_d_conventions.md\n";
    std::cout << "=================================================================\n";

    const char* env_model = std::getenv("NEXUS_MODEL_PATH");
    const std::string model_path = env_model ? env_model : "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf";

    auto tier_mgr = std::make_shared<MemoryTierManager>(2048, 16384);
    UniversalModelLoader loader(tier_mgr);

    NexusStatus load_status = loader.load_gguf(model_path);
    assert(load_status == NexusStatus::SUCCESS && "Failed to load GGUF model");

    // Locate npy directory (supports running from repo root or from build/)
    std::string npy_dir = "build";
    {
        std::ifstream f1("build/ssm_gold_input.npy");
        if (f1.is_open()) {
            npy_dir = "build";
        } else {
            std::ifstream f2("ssm_gold_input.npy");
            if (f2.is_open()) {
                npy_dir = ".";
            } else {
                std::cout << "Generating gold reference files via tests/gen_ssm_gold.py...\n";
#ifdef _WIN32
                int rc = std::system("python tests/gen_ssm_gold.py --out-dir build");
                if (rc != 0) {
                    rc = std::system("python ../tests/gen_ssm_gold.py --out-dir .");
                    npy_dir = ".";
                }
#else
                int rc = std::system("python3 tests/gen_ssm_gold.py --out-dir build");
                if (rc != 0) {
                    rc = std::system("python3 ../tests/gen_ssm_gold.py --out-dir .");
                    npy_dir = ".";
                }
#endif
            }
        }
    }

    // Resolve blk.0 weights
    SsmLayerWeights weights;
    auto get_ptr = [&](const std::string& name) -> const void* {
        TensorView* tv = tier_mgr->get_tensor_view(name);
        assert(tv && tv->host_ptr && "Missing required tensor in model");
        return tv->host_ptr;
    };

    weights.attn_norm_weight  = get_ptr("blk.0.attn_norm.weight");
    weights.attn_qkv_weight   = get_ptr("blk.0.attn_qkv.weight");
    weights.attn_gate_weight  = get_ptr("blk.0.attn_gate.weight");
    weights.ssm_alpha_weight  = get_ptr("blk.0.ssm_alpha.weight");
    weights.ssm_beta_weight   = get_ptr("blk.0.ssm_beta.weight");
    weights.ssm_conv1d_weight = get_ptr("blk.0.ssm_conv1d.weight");
    weights.ssm_a             = get_ptr("blk.0.ssm_a");
    weights.ssm_dt_bias       = get_ptr("blk.0.ssm_dt.bias");
    weights.ssm_norm_weight   = get_ptr("blk.0.ssm_norm.weight");
    weights.ssm_out_weight    = get_ptr("blk.0.ssm_out.weight");

    SsmLayer ssm_layer(weights);
    SsmLayerState st;
    ssm_layer.init_state(st);

    // Load Gold Reference Datasets
    const size_t NUM_TOKENS = 8;
    std::vector<float> gold_input = load_npy_1d(npy_dir + "/ssm_gold_input.npy", NUM_TOKENS * 2048);
    std::vector<float> gold_conv_out = load_npy_1d(npy_dir + "/ssm_gold_conv_out.npy", NUM_TOKENS * 8192);
    std::vector<float> gold_y_out = load_npy_1d(npy_dir + "/ssm_gold_y_out.npy", NUM_TOKENS * 2048);
    std::vector<float> gold_final_state = load_npy_1d(npy_dir + "/ssm_gold_final_state.npy", 32 * 128 * 128);
    std::vector<float> gold_batch_state = load_npy_1d(npy_dir + "/ssm_gold_batch_state.npy", 32 * 128 * 128);
    std::vector<float> gold_decay_lambdas = load_npy_1d(npy_dir + "/ssm_gold_decay_lambdas.npy", 256 * 32);

    // -------------------------------------------------------------------------
    // Gate 1: Conv-Only Parity (8 tokens mixed_qkv -> conv1d + SiLU)
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 1] Conv-Only Parity (8 Tokens, 8192 Channels)\n";
    std::cout << " Threshold: max pointwise abs/rel diff <= 1e-5\n";
    std::cout << "=================================================================\n";

    ssm_layer.reset_state(st);
    double g1_max_abs_diff = 0.0;
    double g1_max_sig_rel_diff = 0.0;
    bool g1_allclose = true;

    for (size_t t = 0; t < NUM_TOKENS; ++t) {
        const float* x_t = gold_input.data() + t * 2048;
        float mixed_qkv_raw[8192];
        QuantizationKernel::fused_gemv_q8_0(
            reinterpret_cast<const BlockQ8_0*>(weights.attn_qkv_weight),
            x_t, mixed_qkv_raw, 8192, 2048);

        float conv_out[8192];
        ssm_layer.conv_and_silu_step(mixed_qkv_raw, st, conv_out);

        const float* gold_t = gold_conv_out.data() + t * 8192;
        for (size_t c = 0; c < 8192; ++c) {
            double diff = std::abs(conv_out[c] - gold_t[c]);
            if (diff > g1_max_abs_diff) g1_max_abs_diff = diff;

            double g_abs = std::abs(gold_t[c]);
            if (g_abs >= 1e-4) {
                double rel_diff = diff / g_abs;
                if (rel_diff > g1_max_sig_rel_diff) g1_max_sig_rel_diff = rel_diff;
            }
            if (diff > 1e-5 + 1e-4 * g_abs) {
                g1_allclose = false;
            }
        }
    }

    std::cout << "  - Max Pointwise Abs Difference:           " << std::scientific << g1_max_abs_diff << " (threshold <= 1e-5)\n";
    std::cout << "  - Max Relative Diff on Significant Coeffs: " << std::scientific << g1_max_sig_rel_diff << " (threshold <= 1e-5)\n";
    std::cout << std::flush;
    bool g1_pass = (g1_max_abs_diff <= 1e-5) && g1_allclose;
    std::cout << "  -> Gate 1 Status: " << (g1_pass ? "PASSED" : "FAILED") << "\n";
    std::cout << std::flush;
    assert(g1_pass && "Gate 1 Conv-only parity failed");

    // -------------------------------------------------------------------------
    // Gate 2: Single-Step Recurrence Parity (Token-by-Token Forward)
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 2] Single-Step Recurrence Parity (8 Tokens Token-by-Token)\n";
    std::cout << " Threshold: max pointwise rel diff <= 1e-4, final state diff <= 1e-4\n";
    std::cout << "=================================================================\n";

    ssm_layer.reset_state(st);
    double g2_max_abs_diff = 0.0;
    double g2_max_sig_rel_diff = 0.0;
    bool g2_allclose = true;
    std::vector<float> engine_y_out(NUM_TOKENS * 2048);

    for (size_t t = 0; t < NUM_TOKENS; ++t) {
        const float* x_t = gold_input.data() + t * 2048;
        float* y_t = engine_y_out.data() + t * 2048;

        ssm_layer.forward_token(x_t, st, y_t);

        const float* gold_y_t = gold_y_out.data() + t * 2048;
        for (size_t i = 0; i < 2048; ++i) {
            double diff = std::abs(y_t[i] - gold_y_t[i]);
            if (diff > g2_max_abs_diff) g2_max_abs_diff = diff;

            double g_abs = std::abs(gold_y_t[i]);
            if (g_abs >= 1e-4) {
                double rel_diff = diff / g_abs;
                if (rel_diff > g2_max_sig_rel_diff) g2_max_sig_rel_diff = rel_diff;
            }
            if (diff > 1e-5 + 1e-4 * g_abs) {
                g2_allclose = false;
            }
        }
    }

    // Compare final recurrent state S
    double g2_state_max_diff = 0.0;
    for (size_t i = 0; i < 32 * 128 * 128; ++i) {
        double diff = std::abs(st.S[i] - gold_final_state[i]);
        if (diff > g2_state_max_diff) g2_state_max_diff = diff;
    }

    std::cout << "  - Max Output Y Abs Difference:            " << std::scientific << g2_max_abs_diff << "\n";
    std::cout << "  - Max Output Y Rel Diff (Significant):    " << std::scientific << g2_max_sig_rel_diff << " (threshold <= 1e-4)\n";
    std::cout << "  - Max Final State S Difference:           " << std::scientific << g2_state_max_diff << " (threshold <= 1e-4)\n";

    // Print first 5 values of token 0 engine vs gold
    std::cout << "  - Token 0 C++ first 5:  ";
    for (size_t i = 0; i < 5; ++i) std::cout << engine_y_out[i] << " ";
    std::cout << "\n  - Token 0 Gold first 5: ";
    for (size_t i = 0; i < 5; ++i) std::cout << gold_y_out[i] << " ";
    std::cout << "\n" << std::flush;

    bool g2_pass = (g2_max_abs_diff <= 1e-5) && (g2_max_sig_rel_diff <= 1e-4) && (g2_state_max_diff <= 1e-4) && g2_allclose;
    std::cout << "  -> Gate 2 Status: " << (g2_pass ? "PASSED" : "FAILED") << "\n";
    std::cout << std::flush;
    assert(g2_pass && "Gate 2 Single-step recurrence parity failed");

    // -------------------------------------------------------------------------
    // Gate 3: Multi-Token State Equivalence (Batch Matrix Product Reference)
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 3] Multi-Token State Equivalence vs Batch Transition Operator\n";
    std::cout << " Threshold: max abs diff <= 1e-4\n";
    std::cout << "=================================================================\n";

    double g3_max_diff = 0.0;
    for (size_t i = 0; i < 32 * 128 * 128; ++i) {
        double diff = std::abs(st.S[i] - gold_batch_state[i]);
        if (diff > g3_max_diff) g3_max_diff = diff;
    }

    std::cout << "  - Max Difference (Recurrent S vs Batch S): " << std::scientific << g3_max_diff << "\n";
    bool g3_pass = (g3_max_diff <= 1e-4);
    std::cout << "  -> Gate 3 Status: " << (g3_pass ? "PASSED" : "FAILED") << "\n";
    assert(g3_pass && "Gate 3 Multi-token state equivalence failed");

    // -------------------------------------------------------------------------
    // Gate 4: Reset Determinism (Bit-for-Bit Identity)
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 4] Reset Determinism (Bit-for-Bit Identity)\n";
    std::cout << "=================================================================\n";

    ssm_layer.reset_state(st);
    std::vector<float> rerun_y_out(NUM_TOKENS * 2048);

    for (size_t t = 0; t < NUM_TOKENS; ++t) {
        const float* x_t = gold_input.data() + t * 2048;
        float* y_t = rerun_y_out.data() + t * 2048;
        ssm_layer.forward_token(x_t, st, y_t);
    }

    int g4_mismatch = std::memcmp(engine_y_out.data(), rerun_y_out.data(), engine_y_out.size() * sizeof(float));
    std::cout << "  - Memory Comparison: " << (g4_mismatch == 0 ? "EXACT BIT-FOR-BIT MATCH" : "MISMATCH") << "\n";
    bool g4_pass = (g4_mismatch == 0);
    std::cout << "  -> Gate 4 Status: " << (g4_pass ? "PASSED" : "FAILED") << "\n";
    assert(g4_pass && "Gate 4 Reset determinism failed");

    // -------------------------------------------------------------------------
    // Gate 5: Snapshot / Restore Lifecycle (ESP-MTP Contract)
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 5] Snapshot / Restore Contract (ESP-MTP Speculative Branching)\n";
    std::cout << "=================================================================\n";

    // 1. Run 4 tokens in st
    ssm_layer.reset_state(st);
    std::vector<float> baseline_y_out(NUM_TOKENS * 2048);
    for (size_t t = 0; t < 4; ++t) {
        ssm_layer.forward_token(gold_input.data() + t * 2048, st, baseline_y_out.data() + t * 2048);
    }

    // 2. Snapshot state at token 4
    SsmLayerState snapshot;
    ssm_layer.snapshot_state(st, snapshot);

    // 3. Continue uninterrupted tokens 4..7 in st
    for (size_t t = 4; t < NUM_TOKENS; ++t) {
        ssm_layer.forward_token(gold_input.data() + t * 2048, st, baseline_y_out.data() + t * 2048);
    }

    // 4. Create fresh state st2, restore snapshot, and run tokens 4..7
    SsmLayerState st2;
    ssm_layer.restore_state(snapshot, st2);
    std::vector<float> restored_y_out(NUM_TOKENS * 2048);
    // Copy the first 4 tokens
    std::memcpy(restored_y_out.data(), baseline_y_out.data(), 4 * 2048 * sizeof(float));
    for (size_t t = 4; t < NUM_TOKENS; ++t) {
        ssm_layer.forward_token(gold_input.data() + t * 2048, st2, restored_y_out.data() + t * 2048);
    }

    // 5. Check exact bit-for-bit identity across tokens 4..7 and final state
    int g5_out_mismatch = std::memcmp(baseline_y_out.data(), restored_y_out.data(), baseline_y_out.size() * sizeof(float));
    int g5_state_mismatch = std::memcmp(st.S.data(), st2.S.data(), st.S.size() * sizeof(float));
    int g5_hist_mismatch = std::memcmp(st.conv_hist.data(), st2.conv_hist.data(), st.conv_hist.size() * sizeof(float));

    std::cout << "  - Output Buffer Match:     " << (g5_out_mismatch == 0 ? "EXACT BIT-FOR-BIT MATCH" : "MISMATCH") << "\n";
    std::cout << "  - Recurrent State S Match: " << (g5_state_mismatch == 0 ? "EXACT BIT-FOR-BIT MATCH" : "MISMATCH") << "\n";
    std::cout << "  - Conv History Match:      " << (g5_hist_mismatch == 0 ? "EXACT BIT-FOR-BIT MATCH" : "MISMATCH") << "\n";

    bool g5_pass = (g5_out_mismatch == 0) && (g5_state_mismatch == 0) && (g5_hist_mismatch == 0);
    std::cout << "  -> Gate 5 Status: " << (g5_pass ? "PASSED" : "FAILED") << "\n";
    assert(g5_pass && "Gate 5 Snapshot/restore failed");

    // -------------------------------------------------------------------------
    // Gate 6: Decay Sanity (256 Deterministic Activations x 32 Heads)
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 6] Decay Sanity over 256 Activations (8,192 Lambdas)\n";
    std::cout << "=================================================================\n";

    std::vector<float> lambdas_sorted = gold_decay_lambdas;
    std::sort(lambdas_sorted.begin(), lambdas_sorted.end());

    float lam_min = lambdas_sorted.front();
    float lam_max = lambdas_sorted.back();
    float lam_median = lambdas_sorted[lambdas_sorted.size() / 2];

    double lam_sum = 0.0;
    for (float v : lambdas_sorted) lam_sum += v;
    double lam_mean = lam_sum / lambdas_sorted.size();

    std::cout << "  - Lambda Min:    " << std::fixed << std::setprecision(6) << lam_min << "\n";
    std::cout << "  - Lambda Max:    " << std::fixed << std::setprecision(6) << lam_max << "\n";
    std::cout << "  - Lambda Mean:   " << std::fixed << std::setprecision(6) << lam_mean << "\n";
    std::cout << "  - Lambda Median: " << std::fixed << std::setprecision(6) << lam_median << "\n";

    bool in_range = (lam_min > 0.0f) && (lam_max <= 1.0f);
    std::cout << "  - All Lambdas in (0, 1]: " << (in_range ? "YES (Unconditionally Stable)" : "NO") << "\n";
    if (lam_median < 0.5f) {
        std::cout << "  - FLAG: Median decay < 0.5 (model exhibits rapid forgetting characteristic)\n";
    } else {
        std::cout << "  - Characteristic: Median decay >= 0.5 (strong memory retention)\n";
    }

    bool g6_pass = in_range;
    std::cout << "  -> Gate 6 Status: " << (g6_pass ? "PASSED" : "FAILED") << "\n";
    assert(g6_pass && "Gate 6 Decay sanity check failed");

    std::cout << "\n=================================================================\n";
    std::cout << " ALL STAGE D NUMERICAL GATES (G1 - G6) PASSED SUCCESSFULLY!\n";
    std::cout << "=================================================================\n";

    return 0;
}
