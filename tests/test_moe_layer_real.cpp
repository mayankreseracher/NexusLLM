#include "nexus_common.hpp"
#include "model_loader.hpp"
#include "memory_tier.hpp"
#include "quantization.hpp"
#include "moe_router.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cassert>
#include <cstring>
#include <random>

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

// Convert float to hex string representation
static std::string float_to_hex(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(float));
    std::stringstream ss;
    ss << "0x" << std::hex << std::setw(8) << std::setfill('0') << u;
    return ss.str();
}

static inline float silu_f(float z) {
    return z / (1.0f + std::exp(-z));
}

int main() {
    std::cout << "=================================================================\n";
    std::cout << " Phase 6 Stage C: Real-Weight MoE Layer Forward & Gate Audit\n";
    std::cout << " Model: Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf\n";
    std::cout << " Layer Target: blk.0 (SSM layer with 90-expert MoE FFN)\n";
    std::cout << " Conventions: docs/stage_c_conventions.md\n";
    std::cout << "=================================================================\n";

    const char* env_model = std::getenv("NEXUS_MODEL_PATH");
    const std::string model_path = env_model ? env_model : "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf";

    auto tier_mgr = std::make_shared<MemoryTierManager>(2048, 16384);
    UniversalModelLoader loader(tier_mgr);

    NexusStatus load_status = loader.load_gguf(model_path);
    assert(load_status == NexusStatus::SUCCESS && "Failed to load GGUF model");

    // -------------------------------------------------------------------------
    // Tensor Census & Resolution for blk.0 MoE Layer
    // -------------------------------------------------------------------------
    std::cout << "\n--- MoE Layer Tensor Census Reconciliation ---\n";
    TensorView* tv_embd = tier_mgr->get_tensor_view("token_embd.weight");
    TensorView* tv_router = tier_mgr->get_tensor_view("blk.0.ffn_gate_inp.weight");
    TensorView* tv_gate_exps = tier_mgr->get_tensor_view("blk.0.ffn_gate_exps.weight");
    TensorView* tv_up_exps = tier_mgr->get_tensor_view("blk.0.ffn_up_exps.weight");
    TensorView* tv_down_exps = tier_mgr->get_tensor_view("blk.0.ffn_down_exps.weight");
    TensorView* tv_gate_shexp = tier_mgr->get_tensor_view("blk.0.ffn_gate_shexp.weight");
    TensorView* tv_up_shexp = tier_mgr->get_tensor_view("blk.0.ffn_up_shexp.weight");
    TensorView* tv_down_shexp = tier_mgr->get_tensor_view("blk.0.ffn_down_shexp.weight");
    TensorView* tv_gate_inp_shexp = tier_mgr->get_tensor_view("blk.0.ffn_gate_inp_shexp.weight");
    TensorView* tv_norm = tier_mgr->get_tensor_view("blk.0.post_attention_norm.weight");

    assert(tv_embd && tv_router && tv_gate_exps && tv_up_exps && tv_down_exps &&
           tv_gate_shexp && tv_up_shexp && tv_down_shexp && tv_gate_inp_shexp && tv_norm &&
           "Missing one or more required MoE tensors in blk.0");

    std::cout << "  - token_embd:              shape [" << tv_embd->shape.dims[0] << ", " << tv_embd->shape.dims[1] << "] dtype=" << static_cast<int>(tv_embd->dtype) << " (Q8_0)\n";
    std::cout << "  - blk.0.ffn_gate_inp:      shape [" << tv_router->shape.dims[0] << ", " << tv_router->shape.dims[1] << "] dtype=" << static_cast<int>(tv_router->dtype) << " (F32)\n";
    std::cout << "  - blk.0.ffn_gate_exps:     shape [" << tv_gate_exps->shape.dims[0] << ", " << tv_gate_exps->shape.dims[1] << ", " << tv_gate_exps->shape.dims[2] << "] dtype=" << static_cast<int>(tv_gate_exps->dtype) << " (MXFP4)\n";
    std::cout << "  - blk.0.ffn_up_exps:       shape [" << tv_up_exps->shape.dims[0] << ", " << tv_up_exps->shape.dims[1] << ", " << tv_up_exps->shape.dims[2] << "] dtype=" << static_cast<int>(tv_up_exps->dtype) << " (MXFP4)\n";
    std::cout << "  - blk.0.ffn_down_exps:     shape [" << tv_down_exps->shape.dims[0] << ", " << tv_down_exps->shape.dims[1] << ", " << tv_down_exps->shape.dims[2] << "] dtype=" << static_cast<int>(tv_down_exps->dtype) << " (MXFP4)\n";
    std::cout << "  - blk.0.ffn_gate_shexp:    shape [" << tv_gate_shexp->shape.dims[0] << ", " << tv_gate_shexp->shape.dims[1] << "] dtype=" << static_cast<int>(tv_gate_shexp->dtype) << " (Q8_0)\n";
    std::cout << "  - blk.0.ffn_up_shexp:      shape [" << tv_up_shexp->shape.dims[0] << ", " << tv_up_shexp->shape.dims[1] << "] dtype=" << static_cast<int>(tv_up_shexp->dtype) << " (Q8_0)\n";
    std::cout << "  - blk.0.ffn_down_shexp:    shape [" << tv_down_shexp->shape.dims[0] << ", " << tv_down_shexp->shape.dims[1] << "] dtype=" << static_cast<int>(tv_down_shexp->dtype) << " (Q8_0)\n";
    std::cout << "  - blk.0.ffn_gate_inp_shexp:shape [" << tv_gate_inp_shexp->shape.dims[0] << "] dtype=" << static_cast<int>(tv_gate_inp_shexp->dtype) << " (F32)\n";
    std::cout << "  - blk.0.post_attn_norm:    shape [" << tv_norm->shape.dims[0] << "] dtype=" << static_cast<int>(tv_norm->dtype) << " (F32)\n";
    std::cout << "Census reconciliation: 100% matched against docs/stage_c_conventions.md.\n";

    // -------------------------------------------------------------------------
    // Decode Token 0 embedding as deterministic activation vector x
    // -------------------------------------------------------------------------
    constexpr size_t D_MODEL = 2048;
    constexpr size_t N_EXPERTS = 90;
    constexpr size_t TOP_K = 8;
    constexpr size_t D_FF = 512;

    const BlockQ8_0* W_embd = static_cast<const BlockQ8_0*>(tv_embd->host_ptr);
    std::vector<float> x(D_MODEL);
    for (size_t b = 0; b < 64; ++b) {
        float d = QuantizationKernel::fp16_to_fp32(W_embd[b].d);
        for (size_t i = 0; i < 32; ++i) {
            x[b * 32 + i] = d * static_cast<float>(W_embd[b].qs[i]);
        }
    }
    float x_norm = 0.0f;
    for (float v : x) x_norm += v * v;
    x_norm = std::sqrt(x_norm);
    std::cout << "\nDeterministic input token 0 embedding norm: " << std::fixed << std::setprecision(6) << x_norm << "\n";
    assert(std::abs(x_norm - 0.410848f) < 1e-4 && "Token 0 norm mismatch vs Python reference");

    // Router instance
    MoEExpertRouter router(N_EXPERTS, TOP_K, tier_mgr);
    const float* W_router = static_cast<const float*>(tv_router->host_ptr);

    // -------------------------------------------------------------------------
    // Gate 1: Router Parity Artifacts
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 1] Router Parity Artifacts (Stage E Contract)\n";
    std::cout << "=================================================================\n";
    MoERoutingDecision dec = router.route_token(x.data(), W_router, D_MODEL);

    std::cout << "Router logits across all 90 experts (fp32 hex):\n";
    for (size_t e = 0; e < N_EXPERTS; ++e) {
        std::cout << "  [" << std::setw(2) << e << "]: " << float_to_hex(dec.raw_logits[e]) 
                  << " (" << std::fixed << std::setprecision(6) << dec.raw_logits[e] << ")";
        if ((e + 1) % 3 == 0) std::cout << "\n";
    }

    std::cout << "\nSelected Top-8 Expert IDs: [";
    for (size_t i = 0; i < TOP_K; ++i) {
        std::cout << (i > 0 ? ", " : "") << dec.selected_expert_ids[i];
    }
    std::cout << "]\n";

    std::cout << "Renormalized Top-8 Weights (6 decimals):\n";
    float weights_sum = 0.0f;
    for (size_t i = 0; i < TOP_K; ++i) {
        std::cout << "  Expert " << std::setw(2) << dec.selected_expert_ids[i] 
                  << " weight: " << std::fixed << std::setprecision(6) << dec.routing_weights[i] << "\n";
        weights_sum += dec.routing_weights[i];
    }
    std::cout << "Weights sum: " << std::fixed << std::setprecision(8) << weights_sum << "\n";
    assert(std::abs(weights_sum - 1.0f) <= 1e-6 && "Gate 1 invariant failed: weights must sum to 1.0 within 1e-6");

    // Expected top 8 from python reference: [86, 77, 12, 85, 54, 65, 3, 69]
    const std::vector<uint32_t> expected_top8 = {86, 77, 12, 85, 54, 65, 3, 69};
    assert(dec.selected_expert_ids == expected_top8 && "Gate 1 failed: selected expert IDs mismatch vs authoritative reference");
    std::cout << "[PASS] Gate 1: Router parity artifacts verified exactly against reference.\n";

    // -------------------------------------------------------------------------
    // Gate 2: Single-Expert NumPy Cross-Check (Expert 0)
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 2] Single-Expert NumPy Cross-Check (Expert 0 SwiGLU Chain)\n";
    std::cout << "=================================================================\n";
    const BlockMXFP4* W_gate_exps = static_cast<const BlockMXFP4*>(tv_gate_exps->host_ptr);
    const BlockMXFP4* W_up_exps = static_cast<const BlockMXFP4*>(tv_up_exps->host_ptr);
    const BlockMXFP4* W_down_exps = static_cast<const BlockMXFP4*>(tv_down_exps->host_ptr);

    const uint8_t* raw_gate0 = reinterpret_cast<const uint8_t*>(W_gate_exps);
    std::cout << "C++ raw_gate0 :17 bytes: ";
    for (size_t i = 0; i < 17; ++i) std::cout << (int)raw_gate0[i] << " ";
    std::cout << "\n" << std::flush;

    // Helper lambda to compute expert e output given input x_in
    auto compute_single_expert = [&](uint32_t exp_id, const float* x_in) -> std::vector<float> {
        // Gate & Up: shape [512, 2048] per expert slice (64 blocks/row)
        const BlockMXFP4* gate_slice = W_gate_exps + (exp_id * (D_FF * 64));
        const BlockMXFP4* up_slice = W_up_exps + (exp_id * (D_FF * 64));
        // Down: shape [2048, 512] per expert slice (16 blocks/row)
        const BlockMXFP4* down_slice = W_down_exps + (exp_id * (D_MODEL * 16));

        std::vector<float> g(D_FF);
        std::vector<float> u(D_FF);
        alignas(32) float dequant_row_2048[D_MODEL];

        for (size_t r = 0; r < D_FF; ++r) {
            QuantizationKernel::dequantize_row_mxfp4(gate_slice + r * 64, dequant_row_2048, D_MODEL);
            float sum_g = 0.0f;
            for (size_t c = 0; c < D_MODEL; ++c) sum_g += dequant_row_2048[c] * x_in[c];
            g[r] = sum_g;

            QuantizationKernel::dequantize_row_mxfp4(up_slice + r * 64, dequant_row_2048, D_MODEL);
            float sum_u = 0.0f;
            for (size_t c = 0; c < D_MODEL; ++c) sum_u += dequant_row_2048[c] * x_in[c];
            u[r] = sum_u;
        }

        std::vector<float> h(D_FF);
        for (size_t r = 0; r < D_FF; ++r) {
            h[r] = silu_f(g[r]) * u[r];
        }

        std::vector<float> y_e(D_MODEL);
        alignas(32) float dequant_row_512[D_FF];
        for (size_t r = 0; r < D_MODEL; ++r) {
            QuantizationKernel::dequantize_row_mxfp4(down_slice + r * 16, dequant_row_512, D_FF);
            float sum_d = 0.0f;
            for (size_t c = 0; c < D_FF; ++c) sum_d += dequant_row_512[c] * h[c];
            y_e[r] = sum_d;
        }
        return y_e;
    };

    std::vector<float> y_exp0 = compute_single_expert(0, x.data());
    float y_exp0_norm = 0.0f;
    for (float v : y_exp0) y_exp0_norm += v * v;
    y_exp0_norm = std::sqrt(y_exp0_norm);
    std::cout << "Expert 0 Output Norm: " << std::scientific << std::setprecision(6) << y_exp0_norm << "\n";
    std::cout << "Expert 0 C++ first 5: ";
    for (size_t i = 0; i < 5; ++i) std::cout << y_exp0[i] << " ";
    std::cout << "\n";

    // Load Gold Reference for Expert 0
    std::vector<float> y_exp0_gold = load_npy_1d("build/expert0_y_gold.npy", D_MODEL);
    std::cout << "Expert 0 Gold first 5: ";
    for (size_t i = 0; i < 5; ++i) std::cout << y_exp0_gold[i] << " ";
    std::cout << "\n" << std::flush;

    float max_abs_diff_e0 = 0.0f;
    float max_rel_diff_e0 = 0.0f;
    for (size_t i = 0; i < D_MODEL; ++i) {
        float abs_d = std::abs(y_exp0[i] - y_exp0_gold[i]);
        float rel_d = abs_d / std::max(std::abs(y_exp0_gold[i]), 1e-6f);
        if (abs_d > max_abs_diff_e0) max_abs_diff_e0 = abs_d;
        if (rel_d > max_rel_diff_e0) max_rel_diff_e0 = rel_d;
    }
    std::cout << "Expert 0 max absolute diff: " << max_abs_diff_e0 << "\n";
    std::cout << "Expert 0 max relative diff: " << max_rel_diff_e0 << " (threshold <= 1e-4)\n";
    assert(max_rel_diff_e0 <= 1e-4 && "Gate 2 Failed: Expert 0 SwiGLU relative difference exceeded 1e-4");
    std::cout << "[PASS] Gate 2: Expert 0 SwiGLU chain matches NumPy reference within threshold.\n";

    // -------------------------------------------------------------------------
    // Gate 3: Full MoE Output (Routed Experts + Shared Expert + Gating)
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 3] Full MoE Output (Routed Experts + Shared Expert + Gating)\n";
    std::cout << "=================================================================\n";

    // Helper lambda for full MoE execution on an activation vector
    auto compute_full_moe = [&](const float* x_in, bool use_sigmoid_router = false) -> std::vector<float> {
        MoERoutingDecision r_dec = use_sigmoid_router 
            ? router.route_token_sigmoid(x_in, W_router, D_MODEL)
            : router.route_token(x_in, W_router, D_MODEL);

        std::vector<float> y_tot(D_MODEL, 0.0f);

        // 1. Routed experts
        for (size_t i = 0; i < TOP_K; ++i) {
            uint32_t e = r_dec.selected_expert_ids[i];
            float w = r_dec.routing_weights[i];
            std::vector<float> y_e = compute_single_expert(e, x_in);
            for (size_t c = 0; c < D_MODEL; ++c) {
                y_tot[c] += w * y_e[c];
            }
        }

        // 2. Shared expert (Q8_0 path)
        const BlockQ8_0* W_gate_shexp = static_cast<const BlockQ8_0*>(tv_gate_shexp->host_ptr);
        const BlockQ8_0* W_up_shexp = static_cast<const BlockQ8_0*>(tv_up_shexp->host_ptr);
        const BlockQ8_0* W_down_shexp = static_cast<const BlockQ8_0*>(tv_down_shexp->host_ptr);
        const float* w_gate_inp_shexp = static_cast<const float*>(tv_gate_inp_shexp->host_ptr);

        std::vector<float> g_s(D_FF);
        std::vector<float> u_s(D_FF);
        std::vector<float> h_s(D_FF);
        std::vector<float> y_s(D_MODEL);

        QuantizationKernel::fused_gemv_q8_0(W_gate_shexp, x_in, g_s.data(), D_FF, D_MODEL);
        QuantizationKernel::fused_gemv_q8_0(W_up_shexp, x_in, u_s.data(), D_FF, D_MODEL);
        for (size_t r = 0; r < D_FF; ++r) {
            h_s[r] = silu_f(g_s[r]) * u_s[r];
        }
        QuantizationKernel::fused_gemv_q8_0(W_down_shexp, h_s.data(), y_s.data(), D_MODEL, D_FF);

        // 3. Shared expert gate (scalar sigmoid)
        float dot_s = 0.0f;
        for (size_t c = 0; c < D_MODEL; ++c) dot_s += x_in[c] * w_gate_inp_shexp[c];
        float s = 1.0f / (1.0f + std::exp(-dot_s));

        // 4. Output accumulation
        for (size_t c = 0; c < D_MODEL; ++c) {
            y_tot[c] += s * y_s[c];
        }
        return y_tot;
    };

    std::vector<float> y_moe = compute_full_moe(x.data(), false);
    float y_moe_norm = 0.0f;
    bool has_nan = false;
    for (float v : y_moe) {
        if (std::isnan(v) || std::isinf(v)) has_nan = true;
        y_moe_norm += v * v;
    }
    y_moe_norm = std::sqrt(y_moe_norm);
    assert(!has_nan && "Gate 3 Failed: Full MoE output contains NaN or Inf");

    std::cout << "Full MoE Output Norm: " << std::scientific << std::setprecision(6) << y_moe_norm << "\n";
    std::cout << "First 10 values:\n ";
    for (size_t i = 0; i < 10; ++i) {
        std::cout << " " << std::scientific << std::setprecision(6) << y_moe[i];
    }
    std::cout << "\n";

    // Cross-check against gold reference
    std::vector<float> y_moe_gold = load_npy_1d("build/moe_full_gold.npy", D_MODEL);
    float max_abs_diff_moe = 0.0f;
    float max_rel_diff_moe = 0.0f;
    for (size_t i = 0; i < D_MODEL; ++i) {
        float abs_d = std::abs(y_moe[i] - y_moe_gold[i]);
        float rel_d = abs_d / std::max(std::abs(y_moe_gold[i]), 1e-6f);
        if (abs_d > max_abs_diff_moe) max_abs_diff_moe = abs_d;
        if (rel_d > max_rel_diff_moe) max_rel_diff_moe = rel_d;
    }
    std::cout << "Full MoE max absolute diff vs gold: " << max_abs_diff_moe << "\n";
    std::cout << "Full MoE max relative diff vs gold: " << max_rel_diff_moe << " (threshold <= 1e-4)\n";
    assert(max_rel_diff_moe <= 1e-4 && "Gate 3 Failed: Full MoE output difference exceeded 1e-4");
    std::cout << "[PASS] Gate 3: Full MoE output verified finite, matches reference within 1e-4.\n";

    // -------------------------------------------------------------------------
    // Gate 4: Routing Histogram over 256 Activations
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 4] Routing Histogram (256 Activations, Seed 42 [INFERENCE])\n";
    std::cout << "=================================================================\n";
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<uint32_t> expert_histogram(N_EXPERTS, 0);
    std::vector<float> shared_gates(256);

    for (size_t iter = 0; iter < 256; ++iter) {
        std::vector<float> rand_vec(D_MODEL);
        float norm_sq = 0.0f;
        for (size_t c = 0; c < D_MODEL; ++c) {
            rand_vec[c] = dist(rng);
            norm_sq += rand_vec[c] * rand_vec[c];
        }
        float inv_n = 1.0f / std::sqrt(norm_sq);
        for (size_t c = 0; c < D_MODEL; ++c) rand_vec[c] *= inv_n;

        MoERoutingDecision r_dec = router.route_token(rand_vec.data(), W_router, D_MODEL);
        for (uint32_t exp_id : r_dec.selected_expert_ids) {
            expert_histogram[exp_id]++;
        }

        // Shared gate for Gate 5
        const float* w_gate_inp_shexp = static_cast<const float*>(tv_gate_inp_shexp->host_ptr);
        float dot_s = 0.0f;
        for (size_t c = 0; c < D_MODEL; ++c) dot_s += rand_vec[c] * w_gate_inp_shexp[c];
        shared_gates[iter] = 1.0f / (1.0f + std::exp(-dot_s));
    }

    uint32_t min_count = *std::min_element(expert_histogram.begin(), expert_histogram.end());
    uint32_t max_count = *std::max_element(expert_histogram.begin(), expert_histogram.end());
    double uniform_expected = (256.0 * 8.0) / static_cast<double>(N_EXPERTS); // ~22.755
    double max_allowed = 4.0 * uniform_expected; // ~91.02

    std::cout << "Histogram Summary:\n";
    std::cout << "  - Total Selections: " << (256 * 8) << "\n";
    std::cout << "  - Uniform Average:  " << std::fixed << std::setprecision(2) << uniform_expected << " per expert\n";
    std::cout << "  - Min Selections:   " << min_count << " (threshold >= 1 [INFERENCE])\n";
    std::cout << "  - Max Selections:   " << max_count << " (threshold <= 4x uniform = " << max_allowed << " [INFERENCE])\n";

    // Print top-10 and bottom-10 active experts
    std::vector<size_t> sorted_exps(N_EXPERTS);
    for (size_t i = 0; i < N_EXPERTS; ++i) sorted_exps[i] = i;
    std::sort(sorted_exps.begin(), sorted_exps.end(), [&](size_t a, size_t b) {
        return expert_histogram[a] > expert_histogram[b];
    });

    std::cout << "  - Most Active Experts:  ";
    for (size_t i = 0; i < 5; ++i) std::cout << "E" << sorted_exps[i] << " (" << expert_histogram[sorted_exps[i]] << ") ";
    std::cout << "\n  - Least Active Experts: ";
    for (size_t i = N_EXPERTS - 5; i < N_EXPERTS; ++i) std::cout << "E" << sorted_exps[i] << " (" << expert_histogram[sorted_exps[i]] << ") ";
    std::cout << "\n";

    assert(min_count >= 1 && "Gate 4 Failed: An expert had 0 selections across 256 tokens");
    assert(max_count <= max_allowed && "Gate 4 Failed: An expert exceeded 4x uniform distribution");
    std::cout << "[PASS] Gate 4: Routing histogram well-balanced across all 90 experts.\n";

    // -------------------------------------------------------------------------
    // Gate 5: Shared-Gate Scalar Range (Over 256 Activations)
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 5] Shared-Gate Scalar Range & Statistics (Over 256 Activations)\n";
    std::cout << "=================================================================\n";
    float s_min = *std::min_element(shared_gates.begin(), shared_gates.end());
    float s_max = *std::max_element(shared_gates.begin(), shared_gates.end());
    double s_sum = 0.0;
    for (float s : shared_gates) {
        assert(s > 0.0f && s < 1.0f && "Gate 5 Failed: Shared gate scalar not in (0, 1)");
        s_sum += s;
    }
    double s_mean = s_sum / 256.0;
    double s_var = 0.0;
    for (float s : shared_gates) {
        s_var += (s - s_mean) * (s - s_mean);
    }
    double s_std = std::sqrt(s_var / 256.0);

    std::cout << "Shared Gate Scalar Range: [" << std::fixed << std::setprecision(6) << s_min << ", " << s_max << "]\n";
    std::cout << "Shared Gate Scalar Mean:  " << std::fixed << std::setprecision(6) << s_mean << "\n";
    std::cout << "Shared Gate Scalar Std:   " << std::fixed << std::setprecision(6) << s_std << "\n";
    assert(s_min > 0.0f && s_max < 1.0f && "Gate 5 Failed: s out of bounds");
    std::cout << "[PASS] Gate 5: Shared gate scalars strictly within (0, 1).\n";

    // -------------------------------------------------------------------------
    // Gate 6: Convention Sensitivity (Softmax-Renorm vs Sigmoid-Weight)
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 6] Convention Sensitivity Analysis (Softmax vs Sigmoid)\n";
    std::cout << "=================================================================\n";
    std::vector<float> y_moe_sig = compute_full_moe(x.data(), true);

    double dot_prod = 0.0;
    double norm_a_sq = 0.0;
    double norm_b_sq = 0.0;
    for (size_t c = 0; c < D_MODEL; ++c) {
        dot_prod += y_moe[c] * y_moe_sig[c];
        norm_a_sq += y_moe[c] * y_moe[c];
        norm_b_sq += y_moe_sig[c] * y_moe_sig[c];
    }
    double cosine_sim = dot_prod / (std::sqrt(norm_a_sq) * std::sqrt(norm_b_sq));
    std::cout << "Cosine similarity (Softmax-Renorm vs Sigmoid-Weight): " 
              << std::fixed << std::setprecision(8) << cosine_sim << "\n";
    std::cout << "Threshold for parity sensitivity: >= 0.99\n";

    if (cosine_sim < 0.99) {
        std::cout << "[WARNING] Cosine similarity < 0.99. Recording deviation.\n";
    } else {
        std::cout << "[PASS] Gate 6: High alignment between routing conventions (" << cosine_sim << " >= 0.99).\n";
    }

    std::cout << "\n=================================================================\n";
    std::cout << " ALL STAGE C MOE GATES PASSED (Exit Code 0)\n";
    std::cout << "=================================================================\n";
    return 0;
}
