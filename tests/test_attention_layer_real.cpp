#include "nexus_common.hpp"
#include "model_loader.hpp"
#include "memory_tier.hpp"
#include "quantization.hpp"
#include "transformer_ops.hpp"
#include "paged_cache.hpp"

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

// Section semantics documentation per GGUF and Qwen 3.5 / 3.6 specs:
// ============================================================================
// M-RoPE Dimension Sections: [11, 11, 10, 0]
// - Sourced from GGUF metadata: qwen35moe.rope.dimension_sections = [11, 11, 10, 0]
// - Total rotary pairs = 11 + 11 + 10 + 0 = 32 pairs = 64 dimensions (dimension_count = 64).
// - Slices define axes for multimodal position encoding:
//   * section 0 (11 pairs = 22 dims): temporal / frame position
//   * section 1 (11 pairs = 22 dims): height / row position
//   * section 2 (10 pairs = 20 dims): width / col position
//   * section 3 ( 0 pairs =  0 dims): reserved
// - For standard text decoding (1D sequence), all spatial/temporal positions collapse
//   to sequence token position p, applying standard rotary angle alpha = p * theta_i
//   across all 32 frequency pairs (64 dimensions), leaving dimensions 64..255 unrotated.
// ============================================================================

// Tolerance definitions (INFERENCE on tolerances: chosen for FP32 accumulator vs NumPy reference):
// - Relative error on vector norms: <= 1e-6
// - Max relative difference on attention output logits: <= 1e-4
static constexpr double TOL_NORM_REL = 1e-6;
static constexpr double TOL_OUTPUT_REL = 1e-4;

int main() {
    std::cout << "=================================================================\n";
    std::cout << " Phase 6 Stage B: Real-Weight Attention Layer Forward & Gate Audit\n";
    std::cout << "=================================================================\n";

    const char* env_model = std::getenv("NEXUS_MODEL_PATH");
    const std::string model_path = env_model ? env_model : "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf";

    // -------------------------------------------------------------------------
    // Gate 1: Tensor Census Verification
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 1] Attention-Layer Tensor Class Census (7 Tensors / Layer)\n";
    std::cout << "=================================================================\n";

    auto tier_mgr = std::make_shared<MemoryTierManager>(2048, 16384);
    UniversalModelLoader loader(tier_mgr);

    NexusStatus load_status = loader.load_gguf(model_path);
    assert(load_status == NexusStatus::SUCCESS && "Failed to load GGUF model");

    const auto& meta = loader.get_metadata();
    std::cout << "  - Architecture: " << meta.architecture << "\n";
    std::cout << "  - Num Hidden Layers: " << meta.num_hidden_layers << " (expected 40)\n";
    assert(meta.num_hidden_layers == 40 && "Expected 40 layers in Qwen3.6 MoE");

    // Verify 7 canonical tensors for attention layer 3
    const std::vector<std::string> expected_attn_tensors = {
        "blk.3.attn_norm.weight",
        "blk.3.attn_q.weight",
        "blk.3.attn_k.weight",
        "blk.3.attn_v.weight",
        "blk.3.attn_q_norm.weight",
        "blk.3.attn_k_norm.weight",
        "blk.3.attn_output.weight"
    };

    size_t found_tensors = 0;
    for (const auto& tname : expected_attn_tensors) {
        TensorView* tv = tier_mgr->get_tensor_view(tname);
        if (tv && tv->host_ptr) {
            std::cout << "    * Found: " << std::left << std::setw(30) << tname
                      << " [";
            for (size_t d = 0; d < tv->shape.dims.size(); ++d) {
                std::cout << (d > 0 ? ", " : "") << tv->shape.dims[d];
            }
            std::cout << "]"
                      << " dtype=" << static_cast<int>(tv->dtype) << "\n";
            found_tensors++;
        } else {
            std::cerr << "    * MISSING: " << tname << "\n";
        }
    }
    assert(found_tensors == 7 && "Gate 1 Failed: Layer 3 missing expected attention tensors");

    // Verify total attention layers across model: exactly 10 layers (every 4th layer: 3, 7, 11, ...)
    size_t total_attn_layers = 0;
    for (size_t l = 0; l < 40; ++l) {
        std::string q_name = "blk." + std::to_string(l) + ".attn_q.weight";
        if (tier_mgr->get_tensor_view(q_name) != nullptr) {
            total_attn_layers++;
        }
    }
    std::cout << "  - Total Full Attention Layers in Model: " << total_attn_layers << " / 40\n";
    std::cout << "  - Total Attention Tensors in Model: " << (total_attn_layers * 7) << "\n";
    assert(total_attn_layers == 10 && "Expected exactly 10 full attention layers (interval=4)");
    std::cout << "[PASS] Gate 1: Attention-layer tensor census verified (7 tensors/layer, 10 layers).\n";

    // -------------------------------------------------------------------------
    // Gate 2: Numerical Gate on Real Weights vs NumPy/gguf-py
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 2] Numerical Gate on Real Layer 3 Weights (16 Tokens, d=2048)\n";
    std::cout << "=================================================================\n";

    constexpr size_t T = 16;
    constexpr size_t D = 2048;
    constexpr size_t H_Q = 16;
    constexpr size_t H_KV = 2;
    constexpr size_t HEAD_DIM = 256;
    constexpr size_t ROPE_DIM = 64;
    constexpr float ROPE_THETA = 10000000.0f;
    constexpr float EPS = 1e-6f;

    // 1. Synthetic activation vector (fixed sinusoidal seed: 0.1 * sin((t * 2048 + d) * 0.017))
    std::vector<float> X(T * D);
    for (size_t i = 0; i < T * D; ++i) {
        X[i] = 0.1f * std::sin(static_cast<float>(i) * 0.017f);
    }

    // 2. RMSNorm(attn_norm)
    TensorView* tv_norm = tier_mgr->get_tensor_view("blk.3.attn_norm.weight");
    assert(tv_norm != nullptr);
    const float* w_norm = static_cast<const float*>(tv_norm->host_ptr);

    std::vector<float> X_norm(T * D);
    for (size_t t = 0; t < T; ++t) {
        const float* x_row = X.data() + t * D;
        float* x_norm_row = X_norm.data() + t * D;
        TransformerOps::rmsnorm(x_row, w_norm, x_norm_row, D, EPS);
    }

    // 3. Projections using real Q8_0 weights
    TensorView* tv_q = tier_mgr->get_tensor_view("blk.3.attn_q.weight");
    TensorView* tv_k = tier_mgr->get_tensor_view("blk.3.attn_k.weight");
    TensorView* tv_v = tier_mgr->get_tensor_view("blk.3.attn_v.weight");
    TensorView* tv_o = tier_mgr->get_tensor_view("blk.3.attn_output.weight");
    assert(tv_q && tv_k && tv_v && tv_o);

    const BlockQ8_0* W_q = static_cast<const BlockQ8_0*>(tv_q->host_ptr);
    const BlockQ8_0* W_k = static_cast<const BlockQ8_0*>(tv_k->host_ptr);
    const BlockQ8_0* W_v = static_cast<const BlockQ8_0*>(tv_v->host_ptr);
    const BlockQ8_0* W_o = static_cast<const BlockQ8_0*>(tv_o->host_ptr);

    // Q_raw has shape [T, 8192] (16 heads x 512)
    // K_raw has shape [T, 512]  (2 heads x 256)
    // V has shape [T, 512]      (2 heads x 256)
    std::vector<float> Q_raw(T * 8192);
    std::vector<float> K_raw(T * 512);
    std::vector<float> V(T * 512);

    for (size_t t = 0; t < T; ++t) {
        const float* x_in = X_norm.data() + t * D;
        QuantizationKernel::fused_gemv_q8_0(W_q, x_in, Q_raw.data() + t * 8192, 8192, D);
        QuantizationKernel::fused_gemv_q8_0(W_k, x_in, K_raw.data() + t * 512, 512, D);
        QuantizationKernel::fused_gemv_q8_0(W_v, x_in, V.data() + t * 512, 512, D);
    }

    // 4. Split Q_raw into Q [T, 16, 256] and Gate [T, 16, 256]
    // Stride-view per head: for each head h, elements 0..255 = Q, elements 256..511 = Gate
    std::vector<float> Q_heads(T * H_Q * HEAD_DIM);
    std::vector<float> Gate_heads(T * H_Q * HEAD_DIM);
    for (size_t t = 0; t < T; ++t) {
        for (size_t h = 0; h < H_Q; ++h) {
            const float* src_head = Q_raw.data() + t * 8192 + h * 512;
            float* dest_q = Q_heads.data() + (t * H_Q + h) * HEAD_DIM;
            float* dest_gate = Gate_heads.data() + (t * H_Q + h) * HEAD_DIM;
            std::memcpy(dest_q, src_head, HEAD_DIM * sizeof(float));
            std::memcpy(dest_gate, src_head + HEAD_DIM, HEAD_DIM * sizeof(float));
        }
    }

    std::vector<float> K_heads = K_raw;
    std::vector<float> V_heads = V;

    // 5. RMSNorm on Q and K heads per Qwen3 semantics (BEFORE RoPE)
    TensorView* tv_q_norm = tier_mgr->get_tensor_view("blk.3.attn_q_norm.weight");
    TensorView* tv_k_norm = tier_mgr->get_tensor_view("blk.3.attn_k_norm.weight");
    assert(tv_q_norm && tv_k_norm);
    const float* w_q_norm = static_cast<const float*>(tv_q_norm->host_ptr);
    const float* w_k_norm = static_cast<const float*>(tv_k_norm->host_ptr);

    for (size_t t = 0; t < T; ++t) {
        for (size_t h = 0; h < H_Q; ++h) {
            float* q_head = Q_heads.data() + (t * H_Q + h) * HEAD_DIM;
            TransformerOps::rmsnorm(q_head, w_q_norm, q_head, HEAD_DIM, EPS);
        }
        for (size_t k = 0; k < H_KV; ++k) {
            float* k_head = K_heads.data() + (t * H_KV + k) * HEAD_DIM;
            TransformerOps::rmsnorm(k_head, w_k_norm, k_head, HEAD_DIM, EPS);
        }
    }

    // 6. Partial RoPE (dimension_count = 64, sections [11, 11, 10, 0])
    for (size_t t = 0; t < T; ++t) {
        float pos = static_cast<float>(t);
        for (size_t p = 0; p < ROPE_DIM / 2; ++p) {
            float theta = 1.0f / std::pow(ROPE_THETA, static_cast<float>(2 * p) / static_cast<float>(ROPE_DIM));
            float alpha = pos * theta;
            float cos_a = std::cos(alpha);
            float sin_a = std::sin(alpha);

            for (size_t h = 0; h < H_Q; ++h) {
                float* q_h = Q_heads.data() + (t * H_Q + h) * HEAD_DIM;
                float x0 = q_h[2 * p];
                float x1 = q_h[2 * p + 1];
                q_h[2 * p]     = x0 * cos_a - x1 * sin_a;
                q_h[2 * p + 1] = x0 * sin_a + x1 * cos_a;
            }
            for (size_t k = 0; k < H_KV; ++k) {
                float* k_h = K_heads.data() + (t * H_KV + k) * HEAD_DIM;
                float x0 = k_h[2 * p];
                float x1 = k_h[2 * p + 1];
                k_h[2 * p]     = x0 * cos_a - x1 * sin_a;
                k_h[2 * p + 1] = x0 * sin_a + x1 * cos_a;
            }
        }
    }

    // 7. Gated Attention: Q_eff = Q * SiLU(gate)
    std::vector<float> Q_eff(T * H_Q * HEAD_DIM);
    for (size_t i = 0; i < T * H_Q * HEAD_DIM; ++i) {
        Q_eff[i] = Q_heads[i] * TransformerOps::silu(Gate_heads[i]);
    }

    // 8. SDPA with GQA broadcast (16 Q heads over 2 KV heads: 8 Q heads per KV head)
    float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    std::vector<float> attn_out_heads(T * H_Q * HEAD_DIM, 0.0f);

    for (size_t h = 0; h < H_Q; ++h) {
        size_t k_idx = h / 8; // GQA KV mapping
        for (size_t i = 0; i < T; ++i) {
            const float* q_vec = Q_eff.data() + (i * H_Q + h) * HEAD_DIM;

            // Compute causal scores against past keys j <= i
            std::vector<float> scores(i + 1);
            float max_s = -1e30f;
            for (size_t j = 0; j <= i; ++j) {
                const float* k_vec = K_heads.data() + (j * H_KV + k_idx) * HEAD_DIM;
                float dot = 0.0f;
                for (size_t d = 0; d < HEAD_DIM; ++d) {
                    dot += q_vec[d] * k_vec[d];
                }
                scores[j] = dot * scale;
                if (scores[j] > max_s) max_s = scores[j];
            }

            // Softmax
            float sum_exp = 0.0f;
            for (size_t j = 0; j <= i; ++j) {
                scores[j] = std::exp(scores[j] - max_s);
                sum_exp += scores[j];
            }
            float inv_sum = 1.0f / sum_exp;
            for (size_t j = 0; j <= i; ++j) {
                scores[j] *= inv_sum;
            }

            // Weighted sum over V
            float* out_head = attn_out_heads.data() + (i * H_Q + h) * HEAD_DIM;
            for (size_t j = 0; j <= i; ++j) {
                const float* v_vec = V_heads.data() + (j * H_KV + k_idx) * HEAD_DIM;
                float w = scores[j];
                for (size_t d = 0; d < HEAD_DIM; ++d) {
                    out_head[d] += w * v_vec[d];
                }
            }
        }
    }

    // 9. Output projection: [4096, 2048]
    // attn_out_heads is [T, 16, 256] -> row of 4096 for each token
    std::vector<float> attn_output(T * D);
    for (size_t t = 0; t < T; ++t) {
        const float* cat_in = attn_out_heads.data() + t * 4096;
        float* out_vec = attn_output.data() + t * D;
        QuantizationKernel::fused_gemv_q8_0(W_o, cat_in, out_vec, D, 4096);
    }

    // Compute Frobenius / L2 Norms
    auto compute_norm = [](const std::vector<float>& vec) -> double {
        double s = 0.0;
        for (float val : vec) s += static_cast<double>(val) * static_cast<double>(val);
        return std::sqrt(s);
    };

    double norm_q = compute_norm(Q_heads);
    double norm_k = compute_norm(K_heads);
    double norm_v = compute_norm(V_heads);
    double norm_gate = compute_norm(Gate_heads);
    double norm_out = compute_norm(attn_output);

    std::cout << std::fixed << std::setprecision(8);
    std::ofstream cpp_v_file("build/cpp_v.bin", std::ios::binary);
    cpp_v_file.write(reinterpret_cast<const char*>(V.data()), V.size() * sizeof(float));
    cpp_v_file.close();

    std::cout << "  - V[:10]: ";
    for (size_t i = 0; i < 10; ++i) std::cout << V[i] << " ";
    std::cout << "\n";
    std::cout << "  - Computed Norms vs Reference:\n";
    std::cout << "    * Norm(Q):           " << std::setw(14) << norm_q << " (Ref: 334.87817383)\n";
    std::cout << "    * Norm(K):           " << std::setw(14) << norm_k << " (Ref: 119.74336243)\n";
    std::cout << "    * Norm(V):           " << std::setw(14) << norm_v << " (Ref:  48.36108780)\n";
    std::cout << "    * Norm(Gate):        " << std::setw(14) << norm_gate << " (Ref: 226.19607544)\n";
    std::cout << "    * Norm(Attn Output): " << std::setw(14) << norm_out << " (Ref:  54.43737793)\n" << std::flush;

    // Read reference binary outputs for exact point-by-point max absolute/relative difference
    std::ifstream ref_file("build/ref_attn_output.bin", std::ios::binary);
    assert(ref_file.good() && "Could not open ref_attn_output.bin");
    std::vector<float> ref_output(T * D);
    ref_file.read(reinterpret_cast<char*>(ref_output.data()), T * D * sizeof(float));

    double max_abs_diff = 0.0;
    double max_norm_rel_diff = 0.0;
    for (size_t i = 0; i < T * D; ++i) {
        double diff = std::abs(static_cast<double>(attn_output[i]) - static_cast<double>(ref_output[i]));
        if (diff > max_abs_diff) max_abs_diff = diff;
        double denom = std::max(1.0, std::abs(static_cast<double>(ref_output[i])));
        double rel = diff / denom;
        if (rel > max_norm_rel_diff) max_norm_rel_diff = rel;
    }

    double q_rel_err = std::abs(norm_q - 334.87817383) / 334.87817383;
    double k_rel_err = std::abs(norm_k - 119.74336243) / 119.74336243;
    double v_rel_err = std::abs(norm_v - 48.36108780) / 48.36108780;
    double gate_rel_err = std::abs(norm_gate - 226.19607544) / 226.19607544;
    double out_rel_err = std::abs(norm_out - 54.43737793) / 54.43737793;

    std::cout << "  - Relative Error on Norms:\n";
    std::cout << "    * Q:           " << q_rel_err << " (limit: <= " << TOL_NORM_REL << ")\n";
    std::cout << "    * K:           " << k_rel_err << " (limit: <= " << TOL_NORM_REL << ")\n";
    std::cout << "    * V:           " << v_rel_err << " (limit: <= " << TOL_NORM_REL << ")\n";
    std::cout << "    * Gate:        " << gate_rel_err << " (limit: <= " << TOL_NORM_REL << ")\n";
    std::cout << "    * Attn Output: " << out_rel_err << " (limit: <= " << TOL_NORM_REL << ")\n";
    std::cout << "  - Pointwise Output Comparison (32,768 elements):\n";
    std::cout << "    * Max Absolute Diff: " << max_abs_diff << " (limit: <= " << TOL_OUTPUT_REL << ")\n";
    std::cout << "    * Max Normalized Rel Diff: " << max_norm_rel_diff << " (limit: <= " << TOL_OUTPUT_REL << ")\n" << std::flush;

    assert(q_rel_err <= TOL_NORM_REL && "Q norm relative error exceeded limit");
    assert(k_rel_err <= TOL_NORM_REL && "K norm relative error exceeded limit");
    assert(v_rel_err <= TOL_NORM_REL && "V norm relative error exceeded limit");
    assert(gate_rel_err <= TOL_NORM_REL && "Gate norm relative error exceeded limit");
    assert(out_rel_err <= TOL_NORM_REL && "Output norm relative error exceeded limit");
    assert(max_abs_diff <= TOL_OUTPUT_REL && "Pointwise absolute difference exceeded limit");
    assert(max_norm_rel_diff <= TOL_OUTPUT_REL && "Pointwise normalized relative difference exceeded limit");

    // Verify all logits are finite
    for (size_t i = 0; i < T * D; ++i) {
        assert(std::isfinite(attn_output[i]) && "Non-finite value detected in attention output");
    }

    std::cout << "[PASS] Gate 2: Real-weight layer 3 forward produces finite outputs matching Python reference within tolerance.\n";

    // -------------------------------------------------------------------------
    // Gate 3: KV-Write Gate into KVBlock (TurboQuant OFF)
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================\n";
    std::cout << " [Gate 3] KV-Write Gate (16 Tokens into One KVBlock, TQ OFF)\n";
    std::cout << "=================================================================\n";

    KVBlock block;
    block.block_id = 42;
    block.ref_count = 1;
    block.owner_id = 1001;
    block.ensure_storage(1 /*num_layers*/, H_KV /*2*/, HEAD_DIM /*256*/, false /*compact_v_only*/);

    assert(block.key_data != nullptr && "Key data must be non-null when compact mode is OFF");
    assert(block.value_data != nullptr && "Value data must be non-null");

    for (size_t t = 0; t < T; ++t) {
        for (size_t kv_h = 0; kv_h < H_KV; ++kv_h) {
            float* k_dest = block.key_data + (kv_h * BLOCK_SIZE * HEAD_DIM) + (t * HEAD_DIM);
            float* v_dest = block.value_data + (kv_h * BLOCK_SIZE * HEAD_DIM) + (t * HEAD_DIM);
            const float* k_src = K_heads.data() + (t * H_KV + kv_h) * HEAD_DIM;
            const float* v_src = V_heads.data() + (t * H_KV + kv_h) * HEAD_DIM;

            std::memcpy(k_dest, k_src, HEAD_DIM * sizeof(float));
            std::memcpy(v_dest, v_src, HEAD_DIM * sizeof(float));
        }
        if (t + 1 > block.tokens_occupied) block.tokens_occupied = t + 1;
    }

    std::cout << "  - tokens_occupied: " << block.tokens_occupied << " (expected 16)\n";
    std::cout << "  - ref_count:       " << block.ref_count << " (expected 1)\n";
    std::cout << "  - block_id:        " << block.block_id << "\n";
    std::cout << "  - owner_id:        " << block.owner_id << "\n";
    assert(block.tokens_occupied == 16 && "KVBlock tokens_occupied must be exactly 16");
    assert(block.ref_count == 1 && "KVBlock ref_count must be exactly 1");

    // Verify stored data integrity
    for (size_t t = 0; t < T; ++t) {
        for (size_t kv_h = 0; kv_h < H_KV; ++kv_h) {
            const float* k_dest = block.key_data + (kv_h * BLOCK_SIZE * HEAD_DIM) + (t * HEAD_DIM);
            const float* v_dest = block.value_data + (kv_h * BLOCK_SIZE * HEAD_DIM) + (t * HEAD_DIM);
            const float* k_src = K_heads.data() + (t * H_KV + kv_h) * HEAD_DIM;
            const float* v_src = V_heads.data() + (t * H_KV + kv_h) * HEAD_DIM;

            int k_diff = std::memcmp(k_dest, k_src, HEAD_DIM * sizeof(float));
            int v_diff = std::memcmp(v_dest, v_src, HEAD_DIM * sizeof(float));
            assert(k_diff == 0 && "Key data bit integrity violated");
            assert(v_diff == 0 && "Value data bit integrity violated");
        }
    }
    std::cout << "  - Bit integrity of stored K and V across all 16 slots: 100% Bit-Identical.\n";
    std::cout << "[PASS] Gate 3: KVBlock write verified (tokens_occupied=16, ref_count=1, bit-identical).\n";

    std::cout << "\n=================================================================\n";
    std::cout << " ALL STAGE B GATES PASSED (100% REAL-WEIGHT NUMERICAL CONFORMANCE)\n";
    std::cout << "=================================================================\n";
    return 0;
}
