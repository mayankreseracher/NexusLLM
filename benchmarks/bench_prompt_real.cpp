#include "nexus_common.hpp"
#include "model_loader.hpp"
#include "detokenizer.hpp"
#include "memory_tier.hpp"
#include "quantization.hpp"
#include "transformer_ops.hpp"
#include "paged_cache.hpp"
#include "moe_router.hpp"
#include "ssm_gdn.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <set>
#include <cmath>
#include <cassert>
#include <cstring>
#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <chrono>
#include <filesystem>
#if !defined(_WIN32)
#include <sys/resource.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

using namespace nexus;

// Constants for Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE
constexpr size_t D_MODEL = 2048;
constexpr size_t VOCAB_SIZE = 248320;
constexpr size_t NUM_LAYERS = 40;
constexpr size_t NUM_ATTN_LAYERS = 10;
constexpr size_t NUM_SSM_LAYERS = 30;

// Attention constants
constexpr size_t H_Q = 16;
constexpr size_t H_KV = 2;
constexpr size_t HEAD_DIM = 256;
constexpr size_t ROPE_DIM = 64;
constexpr float ROPE_THETA = 10000000.0f;
constexpr float NORM_EPS = 1e-6f;

// MoE constants
constexpr size_t N_EXPERTS = 90;
constexpr size_t TOP_K = 8;
constexpr size_t D_FF = 512;

static inline float silu_f(float z) {
    return z / (1.0f + std::exp(-z));
}

static std::string float_to_hex(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(float));
    std::stringstream ss;
    ss << "0x" << std::hex << std::setw(8) << std::setfill('0') << u;
    return ss.str();
}

struct AttnWeights {
    const float* attn_norm = nullptr;
    const BlockQ8_0* W_q = nullptr;
    const BlockQ8_0* W_k = nullptr;
    const BlockQ8_0* W_v = nullptr;
    const float* w_q_norm = nullptr;
    const float* w_k_norm = nullptr;
    const BlockQ8_0* W_o = nullptr;
};

struct MoEWeights {
    const float* post_attention_norm = nullptr;
    const float* W_router = nullptr;
    const BlockMXFP4* W_gate_exps = nullptr;
    const BlockMXFP4* W_up_exps = nullptr;
    const BlockMXFP4* W_down_exps = nullptr;
    const BlockQ8_0* W_gate_shexp = nullptr;
    const BlockQ8_0* W_up_shexp = nullptr;
    const BlockQ8_0* W_down_shexp = nullptr;
    const float* w_gate_inp_shexp = nullptr;
};

struct LayerData {
    size_t layer_idx = 0;
    bool is_attention = false;
    size_t attn_idx = 0;
    size_t ssm_idx = 0;

    const float* attn_norm = nullptr;
    AttnWeights attn;
    std::unique_ptr<SsmLayer> ssm;
    MoEWeights moe;
};

struct ModelWeights {
    const BlockQ8_0* W_embd = nullptr;
    const float* w_output_norm = nullptr;
    const BlockQ8_0* W_output = nullptr;
    std::vector<LayerData> layers;
};

// Compute single expert SwiGLU down-projection
static void compute_single_expert(const MoEWeights& moe, uint32_t exp_id, const float* x_in, float* y_e) {
    const BlockMXFP4* gate_slice = moe.W_gate_exps + (exp_id * (D_FF * 64));
    const BlockMXFP4* up_slice = moe.W_up_exps + (exp_id * (D_FF * 64));
    const BlockMXFP4* down_slice = moe.W_down_exps + (exp_id * (D_MODEL * 16));

    float g[D_FF];
    float u[D_FF];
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

    float h[D_FF];
    for (size_t r = 0; r < D_FF; ++r) {
        h[r] = silu_f(g[r]) * u[r];
    }

    alignas(32) float dequant_row_512[D_FF];
    for (size_t r = 0; r < D_MODEL; ++r) {
        QuantizationKernel::dequantize_row_mxfp4(down_slice + r * 16, dequant_row_512, D_FF);
        float sum_d = 0.0f;
        for (size_t c = 0; c < D_FF; ++c) sum_d += dequant_row_512[c] * h[c];
        y_e[r] = sum_d;
    }
}

// Full MoE execution: Top-8 routed experts + Shared expert with scalar sigmoid modulation
static void compute_moe(const MoEWeights& moe, const float* h_norm, MoEExpertRouter& router, float* out_delta2) {
    MoERoutingDecision r_dec = router.route_token(h_norm, moe.W_router, D_MODEL);
    std::fill(out_delta2, out_delta2 + D_MODEL, 0.0f);

    std::vector<std::vector<float>> exp_outputs(TOP_K, std::vector<float>(D_MODEL));
#if defined(_OPENMP)
    #pragma omp parallel for schedule(dynamic)
#endif
    for (size_t i = 0; i < TOP_K; ++i) {
        uint32_t exp_id = r_dec.selected_expert_ids[i];
        compute_single_expert(moe, exp_id, h_norm, exp_outputs[i].data());
    }

    for (size_t i = 0; i < TOP_K; ++i) {
        float w = r_dec.routing_weights[i];
        for (size_t c = 0; c < D_MODEL; ++c) {
            out_delta2[c] += w * exp_outputs[i][c];
        }
    }

    // Shared expert (Q8_0 path)
    float g_s[D_FF];
    float u_s[D_FF];
    float h_s[D_FF];
    float y_s[D_MODEL];

    QuantizationKernel::fused_gemv_q8_0(moe.W_gate_shexp, h_norm, g_s, D_FF, D_MODEL);
    QuantizationKernel::fused_gemv_q8_0(moe.W_up_shexp, h_norm, u_s, D_FF, D_MODEL);
    for (size_t r = 0; r < D_FF; ++r) {
        h_s[r] = silu_f(g_s[r]) * u_s[r];
    }
    QuantizationKernel::fused_gemv_q8_0(moe.W_down_shexp, h_s, y_s, D_MODEL, D_FF);

    // Shared expert gate (scalar sigmoid)
    float dot_s = 0.0f;
    for (size_t c = 0; c < D_MODEL; ++c) dot_s += h_norm[c] * moe.w_gate_inp_shexp[c];
    float s = 1.0f / (1.0f + std::exp(-dot_s));

    for (size_t c = 0; c < D_MODEL; ++c) {
        out_delta2[c] += s * y_s[c];
    }
}

// Full Attention execution: Q/K/V + Norms + RoPE + Gated Attention + SDPA with paged multi-block lookup + Output projection
static void compute_attn(const AttnWeights& attn, size_t l_attn, size_t pos,
                         const float* x_norm1, const std::vector<KVBlock*>& kv_blocks, float* out_delta1) {
    float Q_raw[8192];
    float K_raw[512];
    float V_raw[512];

    QuantizationKernel::fused_gemv_q8_0(attn.W_q, x_norm1, Q_raw, 8192, D_MODEL);
    QuantizationKernel::fused_gemv_q8_0(attn.W_k, x_norm1, K_raw, 512, D_MODEL);
    QuantizationKernel::fused_gemv_q8_0(attn.W_v, x_norm1, V_raw, 512, D_MODEL);

    float Q_heads[H_Q * HEAD_DIM];
    float Gate_heads[H_Q * HEAD_DIM];
    for (size_t h = 0; h < H_Q; ++h) {
        const float* src = Q_raw + h * 512;
        std::memcpy(Q_heads + h * HEAD_DIM, src, HEAD_DIM * sizeof(float));
        std::memcpy(Gate_heads + h * HEAD_DIM, src + HEAD_DIM, HEAD_DIM * sizeof(float));
    }

    float K_heads[H_KV * HEAD_DIM];
    float V_heads[H_KV * HEAD_DIM];
    std::memcpy(K_heads, K_raw, H_KV * HEAD_DIM * sizeof(float));
    std::memcpy(V_heads, V_raw, H_KV * HEAD_DIM * sizeof(float));

    for (size_t h = 0; h < H_Q; ++h) {
        TransformerOps::rmsnorm(Q_heads + h * HEAD_DIM, attn.w_q_norm, Q_heads + h * HEAD_DIM, HEAD_DIM, NORM_EPS);
    }
    for (size_t k = 0; k < H_KV; ++k) {
        TransformerOps::rmsnorm(K_heads + k * HEAD_DIM, attn.w_k_norm, K_heads + k * HEAD_DIM, HEAD_DIM, NORM_EPS);
    }

    float pos_f = static_cast<float>(pos);
    for (size_t p = 0; p < ROPE_DIM / 2; ++p) {
        float theta = 1.0f / std::pow(ROPE_THETA, static_cast<float>(2 * p) / static_cast<float>(ROPE_DIM));
        float alpha = pos_f * theta;
        float cos_a = std::cos(alpha);
        float sin_a = std::sin(alpha);

        for (size_t h = 0; h < H_Q; ++h) {
            float* q_h = Q_heads + h * HEAD_DIM;
            float x0 = q_h[2 * p];
            float x1 = q_h[2 * p + 1];
            q_h[2 * p]     = x0 * cos_a - x1 * sin_a;
            q_h[2 * p + 1] = x0 * sin_a + x1 * cos_a;
        }
        for (size_t k = 0; k < H_KV; ++k) {
            float* k_h = K_heads + k * HEAD_DIM;
            float x0 = k_h[2 * p];
            float x1 = k_h[2 * p + 1];
            k_h[2 * p]     = x0 * cos_a - x1 * sin_a;
            k_h[2 * p + 1] = x0 * sin_a + x1 * cos_a;
        }
    }

    float Q_eff[H_Q * HEAD_DIM];
    for (size_t i = 0; i < H_Q * HEAD_DIM; ++i) {
        Q_eff[i] = Q_heads[i] * silu_f(Gate_heads[i]);
    }

    // Write K_heads and V_heads to Paged KVBlock pool
    size_t stride = H_KV * BLOCK_SIZE * HEAD_DIM;
    size_t b_idx = pos / BLOCK_SIZE;
    size_t slot = pos % BLOCK_SIZE;
    assert(b_idx < kv_blocks.size());
    KVBlock* curr_blk = kv_blocks[b_idx];

    for (size_t kv_h = 0; kv_h < H_KV; ++kv_h) {
        float* k_dst = curr_blk->key_data + (l_attn * stride) + (kv_h * BLOCK_SIZE * HEAD_DIM) + (slot * HEAD_DIM);
        float* v_dst = curr_blk->value_data + (l_attn * stride) + (kv_h * BLOCK_SIZE * HEAD_DIM) + (slot * HEAD_DIM);
        std::memcpy(k_dst, K_heads + kv_h * HEAD_DIM, HEAD_DIM * sizeof(float));
        std::memcpy(v_dst, V_heads + kv_h * HEAD_DIM, HEAD_DIM * sizeof(float));
    }

    float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    float attn_out_heads[H_Q * HEAD_DIM];
    std::fill(attn_out_heads, attn_out_heads + H_Q * HEAD_DIM, 0.0f);

    for (size_t h = 0; h < H_Q; ++h) {
        size_t kv_h = h / 8;
        const float* q_vec = Q_eff + h * HEAD_DIM;

        std::vector<float> scores(pos + 1);
        float max_s = -1e30f;
        for (size_t j = 0; j <= pos; ++j) {
            size_t j_b_idx = j / BLOCK_SIZE;
            size_t j_slot = j % BLOCK_SIZE;
            KVBlock* j_blk = kv_blocks[j_b_idx];
            const float* k_vec = j_blk->key_data + (l_attn * stride) + (kv_h * BLOCK_SIZE * HEAD_DIM) + (j_slot * HEAD_DIM);
            float dot = 0.0f;
            for (size_t d = 0; d < HEAD_DIM; ++d) {
                dot += q_vec[d] * k_vec[d];
            }
            scores[j] = dot * scale;
            if (scores[j] > max_s) max_s = scores[j];
        }

        float sum_exp = 0.0f;
        for (size_t j = 0; j <= pos; ++j) {
            scores[j] = std::exp(scores[j] - max_s);
            sum_exp += scores[j];
        }
        float inv_sum = 1.0f / sum_exp;
        for (size_t j = 0; j <= pos; ++j) {
            scores[j] *= inv_sum;
        }

        float* out_h = attn_out_heads + h * HEAD_DIM;
        for (size_t j = 0; j <= pos; ++j) {
            size_t j_b_idx = j / BLOCK_SIZE;
            size_t j_slot = j % BLOCK_SIZE;
            KVBlock* j_blk = kv_blocks[j_b_idx];
            const float* v_vec = j_blk->value_data + (l_attn * stride) + (kv_h * BLOCK_SIZE * HEAD_DIM) + (j_slot * HEAD_DIM);
            float w = scores[j];
            for (size_t d = 0; d < HEAD_DIM; ++d) {
                out_h[d] += w * v_vec[d];
            }
        }
    }

    QuantizationKernel::fused_gemv_q8_0(attn.W_o, attn_out_heads, out_delta1, D_MODEL, 4096);
}

struct ForwardCapture {
    bool capture_final_residual = false;
    bool capture_all_layers = false;
    int32_t token_id = -1;
    size_t pos = 0;
    std::vector<float> final_residual; // [D_MODEL], post layer 39 residual stream
    std::vector<float> post_out_norm;  // [D_MODEL], post output_norm
    std::vector<std::vector<float>> layer_inputs;   // [NUM_LAYERS][D_MODEL]
    std::vector<std::vector<float>> layer_post_mix; // [NUM_LAYERS][D_MODEL]
    std::vector<std::vector<float>> layer_outputs;  // [NUM_LAYERS][D_MODEL]
};

// Full 40-layer forward pass for a single token
static void forward_single_token(int32_t token_id, size_t pos,
                                 const ModelWeights& model,
                                 std::vector<SsmLayerState>& ssm_states,
                                 const std::vector<KVBlock*>& kv_blocks,
                                 MoEExpertRouter& router,
                                 float* logits,
                                 ForwardCapture* capture = nullptr) {
    assert(token_id >= 0 && static_cast<size_t>(token_id) < VOCAB_SIZE && "Invalid token_id");
    const BlockQ8_0* embd_row = model.W_embd + (token_id * 64);
    std::vector<float> x(D_MODEL);
    QuantizationKernel::dequantize_row_q8_0(embd_row, x.data(), D_MODEL);

    if (capture && capture->capture_all_layers) {
        capture->layer_inputs.assign(NUM_LAYERS, std::vector<float>());
        capture->layer_post_mix.assign(NUM_LAYERS, std::vector<float>());
        capture->layer_outputs.assign(NUM_LAYERS, std::vector<float>());
    }

    std::vector<float> x_norm1(D_MODEL);
    std::vector<float> delta1(D_MODEL);
    std::vector<float> h(D_MODEL);
    std::vector<float> h_norm2(D_MODEL);
    std::vector<float> delta2(D_MODEL);

    for (size_t l = 0; l < NUM_LAYERS; ++l) {
        if (capture && capture->capture_all_layers) {
            capture->layer_inputs[l] = x;
        }
        const LayerData& layer = model.layers[l];

        // Branch 1: Pre-mixer RMSNorm
        TransformerOps::rmsnorm(x.data(), layer.attn_norm, x_norm1.data(), D_MODEL, NORM_EPS);

        // Mixer
        if (layer.is_attention) {
            compute_attn(layer.attn, layer.attn_idx, pos, x_norm1.data(), kv_blocks, delta1.data());
        } else {
            layer.ssm->forward_token(x_norm1.data(), ssm_states[layer.ssm_idx], delta1.data());
        }

        for (size_t i = 0; i < D_MODEL; ++i) h[i] = x[i] + delta1[i];
        if (capture && capture->capture_all_layers) {
            capture->layer_post_mix[l] = h;
        }

        // Branch 2: Pre-MoE RMSNorm
        TransformerOps::rmsnorm(h.data(), layer.moe.post_attention_norm, h_norm2.data(), D_MODEL, NORM_EPS);

        // MoE
        compute_moe(layer.moe, h_norm2.data(), router, delta2.data());

        for (size_t i = 0; i < D_MODEL; ++i) x[i] = h[i] + delta2[i];
        if (capture && capture->capture_all_layers) {
            capture->layer_outputs[l] = x;
        }
    }

    if (capture && capture->capture_final_residual) {
        capture->token_id = token_id;
        capture->pos = pos;
        capture->final_residual = x;
    }

    // Final Model RMSNorm
    std::vector<float> x_final(D_MODEL);
    TransformerOps::rmsnorm(x.data(), model.w_output_norm, x_final.data(), D_MODEL, NORM_EPS);
    if (capture && capture->capture_final_residual) {
        capture->post_out_norm = x_final;
    }

    // LM Head
#if defined(_OPENMP)
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        size_t chunk = (VOCAB_SIZE + nthreads - 1) / nthreads;
        size_t start = tid * chunk;
        size_t end = std::min(start + chunk, VOCAB_SIZE);
        if (start < end) {
            QuantizationKernel::fused_gemv_q8_0(
                model.W_output + start * 64,
                x_final.data(),
                logits + start,
                end - start,
                D_MODEL
            );
        }
    }
#else
    QuantizationKernel::fused_gemv_q8_0(model.W_output, x_final.data(), logits, VOCAB_SIZE, D_MODEL);
#endif
}

// -----------------------------------------------------------------------------
// Simple JSON prompt parser for benchmarks/reference/prompts.json
// -----------------------------------------------------------------------------
struct PromptEntry {
    std::string name;
    std::vector<int32_t> token_ids;
    size_t n_new_tokens = 128;
};

static void parse_int_tokens_from_slice(const std::string& slice, std::vector<int32_t>& out_ids) {
    out_ids.clear();
    std::string cur;
    auto flush = [&]() {
        if (!cur.empty()) {
            try {
                out_ids.push_back(std::stoi(cur));
            } catch (...) {}
            cur.clear();
        }
    };
    for (char c : slice) {
        if (std::isdigit(static_cast<unsigned char>(c)) || (c == '-' && cur.empty())) {
            cur.push_back(c);
        } else {
            flush();
        }
    }
    flush();
}

static bool extract_json_int_array(const std::string& text,
                                   const std::string& field_name,
                                   std::vector<int32_t>& out_ids) {
    size_t key_pos = text.find("\"" + field_name + "\"");
    if (key_pos == std::string::npos) return false;
    size_t b_open = text.find('[', key_pos);
    size_t b_close = text.find(']', b_open);
    if (b_open == std::string::npos || b_close == std::string::npos) return false;
    parse_int_tokens_from_slice(text.substr(b_open + 1, b_close - b_open - 1), out_ids);
    return !out_ids.empty();
}

static bool parse_prompts_file(const std::string& filepath, const std::string& target_name, PromptEntry& out_entry) {
    std::ifstream f(filepath);
    if (!f.is_open()) return false;

    std::stringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();

    size_t name_pos = text.find("\"" + target_name + "\"");
    if (name_pos == std::string::npos) return false;

    size_t block_start = text.rfind('{', name_pos);
    size_t block_end = text.find('}', name_pos);
    if (block_start == std::string::npos || block_end == std::string::npos) return false;

    std::string block = text.substr(block_start, block_end - block_start + 1);
    out_entry.name = target_name;

    size_t n_pos = block.find("\"n_new_tokens\"");
    if (n_pos != std::string::npos) {
        size_t colon = block.find(':', n_pos);
        if (colon != std::string::npos) {
            size_t val_end = block.find_first_of(",}", colon);
            std::string n_str = block.substr(colon + 1, val_end - colon - 1);
            try {
                out_entry.n_new_tokens = std::stoul(n_str);
            } catch (...) {}
        }
    }

    return extract_json_int_array(block, "token_ids", out_entry.token_ids);
}

static bool parse_int_array_from_json(const std::string& filepath,
                                      const std::string& field_name,
                                      std::vector<int32_t>& out_ids) {
    std::ifstream f(filepath);
    if (!f.is_open()) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    return extract_json_int_array(ss.str(), field_name, out_ids);
}

// Reads expected reference token IDs from JSON ("generated_token_ids" / "token_ids" / "[...]")
// or plain comma/whitespace-separated integer text (ignoring '#' comment lines).
static bool load_expect_tokens_file(const std::string& filepath, std::vector<int32_t>& out_ids) {
    std::ifstream f(filepath);
    if (!f.is_open()) return false;
    std::stringstream ss;
    std::string line;
    while (std::getline(f, line)) {
        size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) line = line.substr(0, hash_pos);
        ss << line << '\n';
    }
    const std::string text = ss.str();

    if (extract_json_int_array(text, "generated_token_ids", out_ids)) return true;
    if (extract_json_int_array(text, "token_ids", out_ids)) return true;

    size_t b_open = text.find('[');
    size_t b_close = (b_open != std::string::npos) ? text.find(']', b_open) : std::string::npos;
    if (b_open != std::string::npos && b_close != std::string::npos) {
        parse_int_tokens_from_slice(text.substr(b_open + 1, b_close - b_open - 1), out_ids);
        return !out_ids.empty();
    }

    parse_int_tokens_from_slice(text, out_ids);
    return !out_ids.empty();
}

static double vec_l2_norm(const std::vector<float>& v) {
    double sum_sq = 0.0;
    for (float val : v) sum_sq += static_cast<double>(val) * static_cast<double>(val);
    return std::sqrt(sum_sq);
}

static bool write_hidden_state_dump(const std::string& filepath,
                                    const ForwardCapture& cap,
                                    int32_t selected_token_id) {
    std::filesystem::path p(filepath);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(filepath);
    if (!out.is_open()) return false;

    out << "# step=0 (first generated token logits from prompt prefill)\n";
    out << "# pos=" << cap.pos << "\n";
    out << "# input_token_id=" << cap.token_id << "\n";
    out << "# selected_token_id=" << selected_token_id << "\n";
    out << "# tensor=residual_post_layer39\n";
    out << "# dim=" << cap.final_residual.size() << "\n";
    out << "# l2_norm=" << std::setprecision(8) << vec_l2_norm(cap.final_residual) << "\n";
    out << "# post_out_norm_l2_norm=" << std::setprecision(8) << vec_l2_norm(cap.post_out_norm) << "\n";
    out << "# columns: index value_f32 ieee754_hex\n";
    for (size_t i = 0; i < cap.final_residual.size(); ++i) {
        out << i << " " << std::scientific << std::setprecision(9) << cap.final_residual[i]
            << " " << float_to_hex(cap.final_residual[i]) << "\n";
    }
    return true;
}

static bool write_layers_dump_dir(const std::string& dirpath, const ForwardCapture& cap) {
    std::filesystem::create_directories(dirpath);
    auto write_bin = [&](const std::string& fname, const std::vector<float>& data) -> bool {
        std::ofstream f(dirpath + "/" + fname, std::ios::binary);
        if (!f.is_open()) return false;
        f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
        return static_cast<bool>(f);
    };
    if (!write_bin("step0_final_residual.bin", cap.final_residual)) return false;
    if (!write_bin("step0_post_out_norm.bin", cap.post_out_norm)) return false;
    for (size_t l = 0; l < cap.layer_inputs.size(); ++l) {
        if (!write_bin("step0_blk" + std::to_string(l) + "_in.bin", cap.layer_inputs[l])) return false;
        if (!write_bin("step0_blk" + std::to_string(l) + "_h.bin", cap.layer_post_mix[l])) return false;
        if (!write_bin("step0_blk" + std::to_string(l) + "_out.bin", cap.layer_outputs[l])) return false;
    }
    return true;
}

struct ExpectStepResult {
    size_t step = 0;
    int32_t nexus_id = -1;
    int32_t expect_id = -1;
    bool exact_match = false;
    int expect_top5_rank = -1;   // 1..5 if expect_id in top-5 candidates, else -1
    int expect_vocab_rank = -1;  // 1..VOCAB_SIZE if live logits evaluated, else -1
    float expect_logit = 0.0f;
    float top1_logit = 0.0f;
};

static bool evaluate_and_save_parity(const std::string& expect_path,
                                     bool expect_approx,
                                     const std::string& parity_out_path,
                                     const std::vector<int32_t>& generated_ids,
                                     const std::vector<int32_t>& expected_ids,
                                     const std::vector<std::vector<int32_t>>& top5_ids,
                                     const std::vector<std::vector<float>>& top5_logits,
                                     const std::vector<ExpectStepResult>* live_step_info,
                                     const GgufDetokenizer* detok) {
    const size_t cmp_len = std::min(generated_ids.size(), expected_ids.size());
    if (cmp_len == 0) return false;

    int32_t first_div_idx = -1;
    size_t exact_matches = 0;
    size_t top5_overlaps = 0;
    size_t top5_evaluated = 0;

    std::vector<ExpectStepResult> results(cmp_len);
    for (size_t s = 0; s < cmp_len; ++s) {
        ExpectStepResult rec;
        if (live_step_info && s < live_step_info->size()) {
            rec = (*live_step_info)[s];
        } else {
            rec.step = s;
            rec.nexus_id = generated_ids[s];
            rec.expect_id = expected_ids[s];
            rec.exact_match = (rec.nexus_id == rec.expect_id);
            if (s < top5_ids.size() && !top5_ids[s].empty()) {
                rec.top1_logit = top5_logits[s][0];
                for (size_t k = 0; k < top5_ids[s].size(); ++k) {
                    if (top5_ids[s][k] == rec.expect_id) {
                        rec.expect_top5_rank = static_cast<int>(k + 1);
                        rec.expect_logit = top5_logits[s][k];
                        break;
                    }
                }
            }
        }

        if (rec.exact_match) {
            exact_matches++;
        } else if (first_div_idx < 0) {
            first_div_idx = static_cast<int32_t>(s);
        }

        if (s < top5_ids.size() && !top5_ids[s].empty()) {
            top5_evaluated++;
            if (rec.expect_top5_rank >= 1) top5_overlaps++;
        }
        results[s] = rec;
    }

    const size_t diverged_count = cmp_len - exact_matches;
    const double div_rate = static_cast<double>(diverged_count) / static_cast<double>(cmp_len);
    const double top5_rate = (top5_evaluated > 0)
        ? (static_cast<double>(top5_overlaps) / static_cast<double>(top5_evaluated))
        : 0.0;

    std::cout << "\n=================================================================\n";
    std::cout << " Parity Comparison vs Reference Tokens\n";
    std::cout << "=================================================================\n";
    std::cout << " Reference File:          " << expect_path << "\n";
    std::cout << " Reference Mode:          " << (expect_approx ? "APPROXIMATE (re-tokenized text)" : "EXACT_IDS") << "\n";
    std::cout << " Compared Steps:          " << cmp_len
              << " (nexus=" << generated_ids.size() << ", reference=" << expected_ids.size() << ")\n";
    std::cout << " First Divergence Index:  " << (first_div_idx >= 0 ? std::to_string(first_div_idx) : "NONE (100% MATCH)") << "\n";
    std::cout << " Exact Matches:           " << exact_matches << " / " << cmp_len
              << " (" << std::fixed << std::setprecision(2) << (100.0 * exact_matches / cmp_len) << "%)\n";
    std::cout << " Divergence Rate:         " << std::fixed << std::setprecision(2) << (100.0 * div_rate)
              << "% (" << diverged_count << " / " << cmp_len << ")\n";
    std::cout << " Top-5 Overlap:           " << top5_overlaps << " / " << top5_evaluated
              << " (" << std::fixed << std::setprecision(2) << (100.0 * top5_rate) << "%)\n\n";

    std::cout << " Per-Step Overlap (first 16 steps + first divergence):\n";
    auto print_step = [&](size_t s) {
        const auto& r = results[s];
        std::cout << "  [Step " << std::setw(3) << s << "] nexus=" << std::setw(6) << r.nexus_id
                  << " | expect=" << std::setw(6) << r.expect_id
                  << " | " << (r.exact_match ? "MATCH    " : "DIVERGED ");
        if (s < top5_ids.size() && !top5_ids[s].empty()) {
            std::cout << "| top5=" << (r.expect_top5_rank > 0 ? "HIT(rank=" + std::to_string(r.expect_top5_rank) + ")" : "MISS       ");
        } else {
            std::cout << "| top5=N/A       ";
        }
        if (r.expect_vocab_rank > 0) {
            std::cout << " | ref_vocab_rank=" << std::setw(6) << r.expect_vocab_rank
                      << " (ref_logit=" << std::fixed << std::setprecision(4) << r.expect_logit
                      << ", top1=" << r.top1_logit << ")";
        }
        if (detok && detok->is_ready()) {
            std::cout << " | \"" << detok->decode_token(r.nexus_id) << "\" vs \""
                      << detok->decode_token(r.expect_id) << "\"";
        }
        std::cout << "\n";
    };
    const size_t show_count = std::min<size_t>(cmp_len, 16);
    for (size_t s = 0; s < show_count; ++s) {
        print_step(s);
    }
    if (first_div_idx >= static_cast<int32_t>(show_count)) {
        std::cout << "  ...\n";
        print_step(static_cast<size_t>(first_div_idx));
    }

    if (!parity_out_path.empty()) {
        std::filesystem::path pp(parity_out_path);
        if (pp.has_parent_path()) std::filesystem::create_directories(pp.parent_path());
        std::ofstream pout(parity_out_path);
        pout << "{\n";
        pout << "  \"reference_file\": \"" << expect_path << "\",\n";
        pout << "  \"reference_mode\": \"" << (expect_approx ? "APPROXIMATE" : "EXACT_IDS") << "\",\n";
        pout << "  \"compared_steps\": " << cmp_len << ",\n";
        pout << "  \"first_divergence_index\": " << first_div_idx << ",\n";
        pout << "  \"exact_matches\": " << exact_matches << ",\n";
        pout << "  \"diverged_tokens\": " << diverged_count << ",\n";
        pout << "  \"divergence_rate\": " << std::setprecision(6) << div_rate << ",\n";
        pout << "  \"top5_evaluated_steps\": " << top5_evaluated << ",\n";
        pout << "  \"top5_overlap_count\": " << top5_overlaps << ",\n";
        pout << "  \"top5_overlap_rate\": " << std::setprecision(6) << top5_rate << ",\n";
        pout << "  \"steps\": [\n";
        for (size_t s = 0; s < cmp_len; ++s) {
            const auto& r = results[s];
            pout << "    {\"step\": " << s
                 << ", \"nexus_id\": " << r.nexus_id
                 << ", \"expect_id\": " << r.expect_id
                 << ", \"exact_match\": " << (r.exact_match ? "true" : "false")
                 << ", \"expect_top5_rank\": " << r.expect_top5_rank
                 << ", \"expect_vocab_rank\": " << r.expect_vocab_rank
                 << ", \"expect_logit\": " << std::setprecision(6) << r.expect_logit
                 << ", \"top1_logit\": " << std::setprecision(6) << r.top1_logit
                 << "}" << (s + 1 < cmp_len ? ",\n" : "\n");
        }
        pout << "  ]\n";
        pout << "}\n";
        std::cout << "\n  Saved parity artifact: " << parity_out_path << "\n";
    }

    return true;
}

static bool parse_run_json_for_compare(const std::string& json_path,
                                       std::vector<int32_t>& out_tokens,
                                       std::vector<std::vector<int32_t>>& out_top5_ids,
                                       std::vector<std::vector<float>>& out_top5_logits) {
    if (!parse_int_array_from_json(json_path, "generated_token_ids", out_tokens)) return false;

    std::ifstream f(json_path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();

    out_top5_ids.clear();
    out_top5_logits.clear();

    // Parse top5_logits_first_3_tokens candidates if present
    for (size_t step = 0; step < 3 && step < out_tokens.size(); ++step) {
        std::string marker = "\"step\": " + std::to_string(step);
        size_t pos = text.find(marker);
        if (pos == std::string::npos) break;
        size_t cand_start = text.find("\"candidates\"", pos);
        size_t cand_end = text.find(']', cand_start);
        if (cand_start == std::string::npos || cand_end == std::string::npos) break;

        std::string block = text.substr(cand_start, cand_end - cand_start);
        std::vector<int32_t> c_ids;
        std::vector<float> c_logits;
        size_t cur = 0;
        while ((cur = block.find("\"token_id\":", cur)) != std::string::npos) {
            size_t c_end = block.find_first_of(",}", cur + 11);
            c_ids.push_back(std::stoi(block.substr(cur + 11, c_end - (cur + 11))));
            size_t l_pos = block.find("\"logit\":", c_end);
            if (l_pos != std::string::npos) {
                size_t l_end = block.find_first_of(",}", l_pos + 8);
                c_logits.push_back(std::stof(block.substr(l_pos + 8, l_end - (l_pos + 8))));
            }
            cur = c_end;
        }
        if (!c_ids.empty()) {
            out_top5_ids.push_back(std::move(c_ids));
            out_top5_logits.push_back(std::move(c_logits));
        }
    }
    return true;
}

int main(int argc, char* argv[]) {
    std::string prompt_name = "P5-kernel";
    std::string prompts_path = "benchmarks/reference/prompts.json";
    const char* env_model = std::getenv("NEXUS_MODEL_PATH");
    std::string model_path = env_model ? env_model : "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf";
    std::string output_dir = "benchmarks/results";
    std::string git_commit = "7e7f11a7ff1ad0107d522efeccd8ebc86872970a";
    std::string detokenize_json_path;
    std::string expect_tokens_path;
    std::string parity_out_path;
    std::string compare_json_path;
    std::string dump_hidden_path;
    std::string dump_layers_dir;
    bool expect_approx = false;
    bool prepend_bos = false;
    bool single_run = false;
    bool no_save_json = false;
    size_t cli_n_new_tokens = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--prompt-name" && i + 1 < argc) prompt_name = argv[++i];
        else if (arg == "--prompts" && i + 1 < argc) prompts_path = argv[++i];
        else if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--output-dir" && i + 1 < argc) output_dir = argv[++i];
        else if (arg == "--git-commit" && i + 1 < argc) git_commit = argv[++i];
        else if (arg == "--detokenize-json" && i + 1 < argc) detokenize_json_path = argv[++i];
        else if (arg == "--expect-tokens" && i + 1 < argc) expect_tokens_path = argv[++i];
        else if (arg == "--parity-out" && i + 1 < argc) parity_out_path = argv[++i];
        else if (arg == "--compare-json" && i + 1 < argc) compare_json_path = argv[++i];
        else if (arg == "--dump-hidden" && i + 1 < argc) dump_hidden_path = argv[++i];
        else if (arg == "--dump-layers-dir" && i + 1 < argc) dump_layers_dir = argv[++i];
        else if (arg == "--expect-approx") expect_approx = true;
        else if (arg == "--prepend-bos") prepend_bos = true;
        else if (arg == "--single-run") single_run = true;
        else if (arg == "--no-save-json") no_save_json = true;
        else if (arg == "--n-new-tokens" && i + 1 < argc) cli_n_new_tokens = std::stoul(argv[++i]);
    }

    if (!detokenize_json_path.empty()) {
        std::vector<int32_t> ids;
        if (!parse_int_array_from_json(detokenize_json_path, "generated_token_ids", ids)) {
            std::cerr << "[FATAL] Could not parse generated_token_ids from: " << detokenize_json_path << "\n";
            return 1;
        }
        auto tier_mgr = std::make_shared<MemoryTierManager>(2048, 16384);
        UniversalModelLoader loader(tier_mgr);
        if (loader.load_gguf(model_path) != NexusStatus::SUCCESS) {
            std::cerr << "[FATAL] Failed to load GGUF model: " << model_path << "\n";
            return 1;
        }
        GgufDetokenizer detok(loader);
        std::cout << "[DETOKENIZE] File: " << detokenize_json_path << " (" << ids.size() << " tokens)\n";
        std::cout << detok.decode(ids) << "\n";
        return 0;
    }

    std::vector<int32_t> expected_tokens;
    bool has_expect_tokens = !expect_tokens_path.empty();
    if (has_expect_tokens) {
        if (!load_expect_tokens_file(expect_tokens_path, expected_tokens)) {
            std::cerr << "[FATAL] Failed to parse reference tokens from: " << expect_tokens_path << "\n";
            return 1;
        }
        if (parity_out_path.empty()) {
            parity_out_path = output_dir + "/" + prompt_name + "-C0-parity.json";
        }
    }

    if (!compare_json_path.empty()) {
        if (!has_expect_tokens) {
            std::cerr << "[FATAL] --compare-json requires --expect-tokens <file>\n";
            return 1;
        }
        std::vector<int32_t> json_tokens;
        std::vector<std::vector<int32_t>> json_top5_ids;
        std::vector<std::vector<float>> json_top5_logits;
        if (!parse_run_json_for_compare(compare_json_path, json_tokens, json_top5_ids, json_top5_logits)) {
            std::cerr << "[FATAL] Failed to parse run JSON: " << compare_json_path << "\n";
            return 1;
        }
        evaluate_and_save_parity(expect_tokens_path, expect_approx, parity_out_path,
                                 json_tokens, expected_tokens, json_top5_ids, json_top5_logits,
                                 nullptr, nullptr);
        return 0;
    }

    std::cout << "=================================================================\n";
    std::cout << " Nexus Engine Benchmark Harness: Prompt Test Runner\n";
    std::cout << " Runner Label:     EXPERIMENTAL_MANUAL_HARNESS\n";
    std::cout << " Model Checkpoint: " << model_path << "\n";
    std::cout << " Target Prompt:    " << prompt_name << "\n";
    std::cout << " Prompts JSON:     " << prompts_path << "\n";
    std::cout << " Configuration:    C0 (TurboQuant OFF, Spin OFF, ESP-MTP OFF)\n";
    std::cout << " KV Geometry:      L_kv=10, H_kv=2, d=256, FP32 storage\n";
    std::cout << "=================================================================\n\n";

    // 1. Check for prompts.json
    PromptEntry entry;
    bool found = parse_prompts_file(prompts_path, prompt_name, entry);
    if (!found) {
        std::cout << "[STATUS] BLOCKED_MISSING_IDS\n\n";
        std::cout << "MISSING: the prompt's token-ID array.\n";
        std::cout << "Target prompt '" << prompt_name << "' was not found in: " << prompts_path << "\n\n";
        std::cout << "Expected JSON format in " << prompts_path << ":\n";
        std::cout << "[\n";
        std::cout << "  {\n";
        std::cout << "    \"name\": \"" << prompt_name << "\",\n";
        std::cout << "    \"token_ids\": [ ... array of integer token IDs ... ],\n";
        std::cout << "    \"n_new_tokens\": 128\n";
        std::cout << "  }\n";
        std::cout << "]\n\n";
        std::cout << "Ask the maintainer to provide " << prompts_path << "\n";
        std::cout << "with the token IDs for the target prompt before proceeding with generation.\n";
        return 2;
    }

    std::cout << "[PASS] Ingested prompt '" << entry.name << "' with " 
              << entry.token_ids.size() << " input token IDs. Target: " 
              << entry.n_new_tokens << " new tokens.\n\n";

    if (cli_n_new_tokens > 0) {
        entry.n_new_tokens = cli_n_new_tokens;
        std::cout << "  [CLI Override] n_new_tokens set to: " << entry.n_new_tokens << "\n\n";
    }

    // 2. Load model weights
    std::cout << "[1/4] Loading model weights into Tier Manager...\n";
    auto tier_mgr = std::make_shared<MemoryTierManager>(2048, 16384);
    UniversalModelLoader loader(tier_mgr);

    NexusStatus load_status = loader.load_gguf(model_path);
    if (load_status != NexusStatus::SUCCESS) {
        std::cerr << "[FATAL] Failed to load GGUF model: " << model_path << "\n";
        return 1;
    }

    if (prepend_bos) {
        int32_t bos_id = loader.get_vocab_view().bos_token_id;
        if (bos_id < 0) bos_id = 248044;
        entry.token_ids.insert(entry.token_ids.begin(), bos_id);
        std::cout << "  [--prepend-bos] Inserted BOS token ID " << bos_id
                  << " -> total input prompt length = " << entry.token_ids.size() << "\n";
    }

    const std::set<size_t> EXPECTED_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
    std::set<size_t> resolved_attn_layers;
    for (size_t l = 0; l < NUM_LAYERS; ++l) {
        std::string q_name = "blk." + std::to_string(l) + ".attn_q.weight";
        if (tier_mgr->get_tensor_view(q_name) != nullptr) {
            resolved_attn_layers.insert(l);
        }
    }
    assert(resolved_attn_layers == EXPECTED_ATTN_LAYERS && "FATAL: Attention layer mismatch!");

    ModelWeights model;
    TensorView* tv_embd = tier_mgr->get_tensor_view("token_embd.weight");
    TensorView* tv_out_norm = tier_mgr->get_tensor_view("output_norm.weight");
    TensorView* tv_out = tier_mgr->get_tensor_view("output.weight");
    assert(tv_embd && tv_out_norm && tv_out && "Missing global tensors");

    model.W_embd = static_cast<const BlockQ8_0*>(tv_embd->host_ptr);
    model.w_output_norm = static_cast<const float*>(tv_out_norm->host_ptr);
    model.W_output = static_cast<const BlockQ8_0*>(tv_out->host_ptr);

    model.layers.resize(NUM_LAYERS);
    size_t attn_counter = 0;
    size_t ssm_counter = 0;

    auto get_ptr = [&](const std::string& name) -> const void* {
        TensorView* tv = tier_mgr->get_tensor_view(name);
        assert(tv && tv->host_ptr && "Missing tensor in model");
        return tv->host_ptr;
    };

    for (size_t l = 0; l < NUM_LAYERS; ++l) {
        LayerData& ld = model.layers[l];
        ld.layer_idx = l;
        std::string pfx = "blk." + std::to_string(l) + ".";

        ld.attn_norm = static_cast<const float*>(get_ptr(pfx + "attn_norm.weight"));
        ld.is_attention = (resolved_attn_layers.count(l) > 0);

        if (ld.is_attention) {
            ld.attn_idx = attn_counter++;
            ld.attn.attn_norm = ld.attn_norm;
            ld.attn.W_q = static_cast<const BlockQ8_0*>(get_ptr(pfx + "attn_q.weight"));
            ld.attn.W_k = static_cast<const BlockQ8_0*>(get_ptr(pfx + "attn_k.weight"));
            ld.attn.W_v = static_cast<const BlockQ8_0*>(get_ptr(pfx + "attn_v.weight"));
            ld.attn.w_q_norm = static_cast<const float*>(get_ptr(pfx + "attn_q_norm.weight"));
            ld.attn.w_k_norm = static_cast<const float*>(get_ptr(pfx + "attn_k_norm.weight"));
            ld.attn.W_o = static_cast<const BlockQ8_0*>(get_ptr(pfx + "attn_output.weight"));
        } else {
            ld.ssm_idx = ssm_counter++;
            SsmLayerWeights sw;
            sw.attn_norm_weight  = ld.attn_norm;
            sw.attn_qkv_weight   = get_ptr(pfx + "attn_qkv.weight");
            sw.attn_gate_weight  = get_ptr(pfx + "attn_gate.weight");
            sw.ssm_alpha_weight  = get_ptr(pfx + "ssm_alpha.weight");
            sw.ssm_beta_weight   = get_ptr(pfx + "ssm_beta.weight");
            sw.ssm_conv1d_weight = get_ptr(pfx + "ssm_conv1d.weight");
            sw.ssm_a             = get_ptr(pfx + "ssm_a");
            sw.ssm_dt_bias       = get_ptr(pfx + "ssm_dt.bias");
            sw.ssm_norm_weight   = get_ptr(pfx + "ssm_norm.weight");
            sw.ssm_out_weight    = get_ptr(pfx + "ssm_out.weight");
            ld.ssm = std::make_unique<SsmLayer>(sw);
        }

        ld.moe.post_attention_norm = static_cast<const float*>(get_ptr(pfx + "post_attention_norm.weight"));
        ld.moe.W_router = static_cast<const float*>(get_ptr(pfx + "ffn_gate_inp.weight"));
        ld.moe.W_gate_exps = static_cast<const BlockMXFP4*>(get_ptr(pfx + "ffn_gate_exps.weight"));
        ld.moe.W_up_exps = static_cast<const BlockMXFP4*>(get_ptr(pfx + "ffn_up_exps.weight"));
        ld.moe.W_down_exps = static_cast<const BlockMXFP4*>(get_ptr(pfx + "ffn_down_exps.weight"));
        ld.moe.W_gate_shexp = static_cast<const BlockQ8_0*>(get_ptr(pfx + "ffn_gate_shexp.weight"));
        ld.moe.W_up_shexp = static_cast<const BlockQ8_0*>(get_ptr(pfx + "ffn_up_shexp.weight"));
        ld.moe.W_down_shexp = static_cast<const BlockQ8_0*>(get_ptr(pfx + "ffn_down_shexp.weight"));
        ld.moe.w_gate_inp_shexp = static_cast<const float*>(get_ptr(pfx + "ffn_gate_inp_shexp.weight"));
    }

    MoEExpertRouter router(N_EXPERTS, TOP_K, tier_mgr);
    size_t total_seq_len = entry.token_ids.size() + entry.n_new_tokens;
    size_t blocks_needed = (total_seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;

    auto kv_mgr = std::make_shared<PagedKVCacheManager>(blocks_needed + 4, NUM_ATTN_LAYERS, H_KV, HEAD_DIM);
    std::vector<int32_t> block_table = kv_mgr->allocate_blocks(blocks_needed);
    assert(block_table.size() == blocks_needed);

    std::vector<KVBlock*> kv_blocks(blocks_needed);
    for (size_t b = 0; b < blocks_needed; ++b) {
        kv_blocks[b] = kv_mgr->get_block(block_table[b]);
        kv_blocks[b]->ensure_storage(NUM_ATTN_LAYERS, H_KV, HEAD_DIM, false);
    }

    std::vector<SsmLayerState> ssm_states(NUM_SSM_LAYERS);
    ForwardCapture step0_capture;
    bool step0_captured = false;

    // Lambda to run one full pass (prefill + decode)
    auto run_benchmark_pass = [&](int run_number,
                                  std::vector<int32_t>& out_tokens,
                                  std::vector<double>& out_latencies_ms,
                                  std::vector<std::vector<int32_t>>& out_top5_ids,
                                  std::vector<std::vector<float>>& out_top5_logits,
                                  std::vector<ExpectStepResult>& out_parity_steps,
                                  double& out_ttft_ms,
                                  double& out_decode_time_s) {
        for (size_t s = 0; s < NUM_SSM_LAYERS; ++s) ssm_states[s].reset();
        for (auto* blk : kv_blocks) {
            std::fill(blk->storage.begin(), blk->storage.end(), 0.0f);
            blk->tokens_occupied = 0;
        }

        out_tokens.clear();
        out_latencies_ms.clear();
        out_top5_ids.clear();
        out_top5_logits.clear();
        out_parity_steps.clear();

        std::vector<float> logits(VOCAB_SIZE);
        size_t P = entry.token_ids.size();

        std::cout << "[Run " << run_number << "] Starting prefill for " << P << " tokens...\n";
        auto t_prefill_start = std::chrono::high_resolution_clock::now();

        // Feed prompt tokens: 0 .. P-1 (capture hidden state on final prefill token for Step 0)
        const bool want_capture = (run_number == 1) && (!dump_hidden_path.empty() || !dump_layers_dir.empty());
        for (size_t pos = 0; pos < P; ++pos) {
            int32_t tid = entry.token_ids[pos];
            ForwardCapture* cap_ptr = nullptr;
            if (want_capture && pos + 1 == P) {
                step0_capture.capture_final_residual = true;
                step0_capture.capture_all_layers = !dump_layers_dir.empty();
                cap_ptr = &step0_capture;
                step0_captured = true;
            }
            forward_single_token(tid, pos, model, ssm_states, kv_blocks, router, logits.data(), cap_ptr);
        }

        auto t_prefill_end = std::chrono::high_resolution_clock::now();
        out_ttft_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
        std::cout << "[Run " << run_number << "] Prefill complete. TTFT: " 
                  << std::fixed << std::setprecision(2) << out_ttft_ms << " ms\n";

        auto get_top5 = [&](const float* lg, size_t step_idx, int32_t& top1,
                            std::vector<int32_t>& top5_i, std::vector<float>& top5_l) {
            for (size_t i = 0; i < VOCAB_SIZE; ++i) {
                assert(!std::isnan(lg[i]) && !std::isinf(lg[i]) && "NaN/Inf detected in logits!");
            }
            std::vector<size_t> cand(VOCAB_SIZE);
            std::iota(cand.begin(), cand.end(), 0);
            std::partial_sort(cand.begin(), cand.begin() + 5, cand.end(), [&](size_t a, size_t b) {
                return lg[a] > lg[b];
            });
            top1 = static_cast<int32_t>(cand[0]);
            assert(top1 >= 0 && static_cast<size_t>(top1) < VOCAB_SIZE && "Token ID out of vocab bounds!");
            top5_i.resize(5);
            top5_l.resize(5);
            for (size_t k = 0; k < 5; ++k) {
                top5_i[k] = static_cast<int32_t>(cand[k]);
                top5_l[k] = lg[cand[k]];
            }

            if (has_expect_tokens && step_idx < expected_tokens.size()) {
                ExpectStepResult rec;
                rec.step = step_idx;
                rec.nexus_id = top1;
                rec.expect_id = expected_tokens[step_idx];
                rec.exact_match = (top1 == rec.expect_id);
                rec.top1_logit = top5_l[0];
                for (size_t k = 0; k < 5; ++k) {
                    if (top5_i[k] == rec.expect_id) {
                        rec.expect_top5_rank = static_cast<int>(k + 1);
                        break;
                    }
                }
                if (rec.expect_id >= 0 && static_cast<size_t>(rec.expect_id) < VOCAB_SIZE) {
                    rec.expect_logit = lg[rec.expect_id];
                    int better = 1;
                    for (size_t v = 0; v < VOCAB_SIZE; ++v) {
                        if (lg[v] > rec.expect_logit) better++;
                    }
                    rec.expect_vocab_rank = better;
                }
                out_parity_steps.push_back(rec);
            }
        };

        // Token 0 from prefill logits
        int32_t cur_token = 0;
        std::vector<int32_t> top5_i(5);
        std::vector<float> top5_l(5);
        get_top5(logits.data(), 0, cur_token, top5_i, top5_l);
        out_tokens.push_back(cur_token);
        out_top5_ids.push_back(top5_i);
        out_top5_logits.push_back(top5_l);

        std::cout << "[Run " << run_number << "] Decoding " << entry.n_new_tokens << " new tokens (greedy, temp 0)...\n";
        std::cout << "  [Step   0] Token ID: " << std::setw(6) << cur_token << " (generated from prompt prefill)\n";

        auto t_decode_start = std::chrono::high_resolution_clock::now();

        // Decode steps 1 .. n_new_tokens - 1
        for (size_t step = 1; step < entry.n_new_tokens; ++step) {
            auto t_step_start = std::chrono::high_resolution_clock::now();
            forward_single_token(cur_token, P + step - 1, model, ssm_states, kv_blocks, router, logits.data());
            get_top5(logits.data(), step, cur_token, top5_i, top5_l);
            out_tokens.push_back(cur_token);
            out_top5_ids.push_back(top5_i);
            out_top5_logits.push_back(top5_l);
            auto t_step_end = std::chrono::high_resolution_clock::now();
            double step_ms = std::chrono::duration<double, std::milli>(t_step_end - t_step_start).count();
            out_latencies_ms.push_back(step_ms);

            if (step % 16 == 0 || step + 1 == entry.n_new_tokens) {
                std::cout << "  [Step " << std::setw(3) << step << "] Token ID: " << std::setw(6) << cur_token 
                          << " | Latency: " << std::fixed << std::setprecision(1) << step_ms << " ms\n";
            }
        }

        auto t_decode_end = std::chrono::high_resolution_clock::now();
        out_decode_time_s = std::chrono::duration<double>(t_decode_end - t_decode_start).count();
    };

    // Execute Run 1
    std::vector<int32_t> r1_tokens;
    std::vector<double> r1_latencies;
    std::vector<std::vector<int32_t>> r1_top5_ids;
    std::vector<std::vector<float>> r1_top5_logits;
    std::vector<ExpectStepResult> r1_parity_steps;
    double r1_ttft_ms = 0.0;
    double r1_decode_time_s = 0.0;
    run_benchmark_pass(1, r1_tokens, r1_latencies, r1_top5_ids, r1_top5_logits, r1_parity_steps, r1_ttft_ms, r1_decode_time_s);

    if (step0_captured && !dump_hidden_path.empty()) {
        if (write_hidden_state_dump(dump_hidden_path, step0_capture, r1_tokens[0])) {
            std::cout << "\n  [Hidden Dump] Saved step-0 final residual stream (2048 floats, hex) -> "
                      << dump_hidden_path << "\n";
        } else {
            std::cerr << "\n  [WARN] Failed to write hidden dump file: " << dump_hidden_path << "\n";
        }
    }
    if (step0_captured && !dump_layers_dir.empty()) {
        if (write_layers_dump_dir(dump_layers_dir, step0_capture)) {
            std::cout << "  [Layer Dump] Saved step-0 layer inputs/outputs (40 layers) -> "
                      << dump_layers_dir << "\n";
        } else {
            std::cerr << "  [WARN] Failed to write layer dump directory: " << dump_layers_dir << "\n";
        }
    }

    // Execute Run 2 (unless --single-run)
    std::vector<int32_t> r2_tokens;
    std::vector<double> r2_latencies;
    std::vector<std::vector<int32_t>> r2_top5_ids;
    std::vector<std::vector<float>> r2_top5_logits;
    std::vector<ExpectStepResult> r2_parity_steps;
    double r2_ttft_ms = 0.0;
    double r2_decode_time_s = 0.0;
    bool bit_identical = true;
    if (!single_run) {
        run_benchmark_pass(2, r2_tokens, r2_latencies, r2_top5_ids, r2_top5_logits, r2_parity_steps, r2_ttft_ms, r2_decode_time_s);
        assert(r1_tokens.size() == r2_tokens.size());
        for (size_t i = 0; i < r1_tokens.size(); ++i) {
            if (r1_tokens[i] != r2_tokens[i]) bit_identical = false;
            for (size_t k = 0; k < 5; ++k) {
                uint32_t h1, h2;
                std::memcpy(&h1, &r1_top5_logits[i][k], sizeof(float));
                std::memcpy(&h2, &r2_top5_logits[i][k], sizeof(float));
                if (h1 != h2) bit_identical = false;
            }
        }
    }

    // Metrics computation (safe when n_new_tokens == 1 and latencies empty)
    double p50_ms = 0.0;
    double p99_ms = 0.0;
    double tok_per_s = 0.0;
    if (!r1_latencies.empty()) {
        std::vector<double> sorted_lat = r1_latencies;
        std::sort(sorted_lat.begin(), sorted_lat.end());
        p50_ms = sorted_lat[sorted_lat.size() / 2];
        p99_ms = sorted_lat[static_cast<size_t>(sorted_lat.size() * 0.99)];
        if (r1_decode_time_s > 0.0) {
            tok_per_s = static_cast<double>(r1_latencies.size()) / r1_decode_time_s;
        }
    }

    double peak_rss_mib = 0.0;
#if !defined(_WIN32)
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    peak_rss_mib = static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
    size_t kv_allocated_bytes = blocks_needed * kv_blocks[0]->storage.size() * sizeof(float);

    std::cout << "\n=================================================================\n";
    std::cout << " Benchmark Results (" << prompt_name << " - C0 Baseline)\n";
    std::cout << " Runner Label:           EXPERIMENTAL_MANUAL_HARNESS\n";
    std::cout << "=================================================================\n";
    std::cout << " TTFT (Prompt Prefill):  " << std::fixed << std::setprecision(2) << r1_ttft_ms << " ms\n";
    std::cout << " Total Decode Time:      " << std::fixed << std::setprecision(2) << r1_decode_time_s << " s\n";
    std::cout << " Decode Throughput:      " << std::fixed << std::setprecision(2) << tok_per_s << " tokens/s\n";
    std::cout << " p50 Token Latency:      " << std::fixed << std::setprecision(2) << p50_ms << " ms\n";
    std::cout << " p99 Token Latency:      " << std::fixed << std::setprecision(2) << p99_ms << " ms\n";
    std::cout << " Peak RSS:               " << std::fixed << std::setprecision(2) << peak_rss_mib << " MiB\n";
    std::cout << " KV Allocated Bytes:     " << (kv_allocated_bytes / 1024.0) << " KiB (" << (kv_allocated_bytes / (1024.0 * 1024.0)) << " MiB)\n";
    if (single_run) {
        std::cout << " Determinism (Run1==Run2): SKIPPED (--single-run)\n\n";
    } else {
        std::cout << " Determinism (Run1==Run2): " << (bit_identical ? "MATCHED (memcmp == 0)" : "DIVERGED") << "\n\n";
    }

    // Save artifacts
    auto save_json = [&](const std::string& out_path,
                         const std::vector<int32_t>& tokens,
                         const std::vector<double>& latencies,
                         const std::vector<std::vector<int32_t>>& top5_ids,
                         const std::vector<std::vector<float>>& top5_logits,
                         double ttft, double dec_time) {
        std::filesystem::path jp(out_path);
        if (jp.has_parent_path()) std::filesystem::create_directories(jp.parent_path());
        std::ofstream out(out_path);
        const double tps = (!latencies.empty() && dec_time > 0.0)
            ? (static_cast<double>(latencies.size()) / dec_time)
            : 0.0;
        out << "{\n";
        out << "  \"git_commit\": \"" << git_commit << "\",\n";
        out << "  \"model_filename\": \"Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf\",\n";
        out << "  \"model_path\": \"" << model_path << "\",\n";
        out << "  \"model_byte_size\": 8639429120,\n";
        out << "  \"model_sha256_prefix16\": \"76c134858856cb51\",\n";
        out << "  \"prompt_name\": \"" << prompt_name << "\",\n";
        out << "  \"prepend_bos\": " << (prepend_bos ? "true" : "false") << ",\n";
        out << "  \"runner_label\": \"EXPERIMENTAL_MANUAL_HARNESS\",\n";
        out << "  \"input_token_count\": " << entry.token_ids.size() << ",\n";
        out << "  \"output_token_count\": " << tokens.size() << ",\n";
        out << "  \"ttft_ms\": " << ttft << ",\n";
        out << "  \"total_decode_time_s\": " << dec_time << ",\n";
        out << "  \"tokens_per_s\": " << tps << ",\n";
        out << "  \"p50_latency_ms\": " << p50_ms << ",\n";
        out << "  \"p99_latency_ms\": " << p99_ms << ",\n";
        out << "  \"per_token_latency_ms\": [";
        for (size_t i = 0; i < latencies.size(); ++i) {
            out << (i > 0 ? ", " : "") << std::fixed << std::setprecision(2) << latencies[i];
        }
        out << "],\n";
        out << "  \"peak_rss_mib\": " << peak_rss_mib << ",\n";
        out << "  \"kv_allocated_bytes\": " << kv_allocated_bytes << ",\n";
        out << "  \"has_nan\": false,\n";
        out << "  \"generated_token_ids\": [";
        for (size_t i = 0; i < tokens.size(); ++i) {
            out << (i > 0 ? ", " : "") << tokens[i];
        }
        out << "],\n";
        out << "  \"top5_logits_first_3_tokens\": [\n";
        for (size_t s = 0; s < std::min<size_t>(3, top5_ids.size()); ++s) {
            out << "    {\n";
            out << "      \"step\": " << s << ",\n";
            out << "      \"selected_token_id\": " << tokens[s] << ",\n";
            out << "      \"candidates\": [\n";
            for (size_t k = 0; k < 5; ++k) {
                out << "        {\"rank\": " << (k + 1)
                    << ", \"token_id\": " << top5_ids[s][k]
                    << ", \"logit\": " << std::fixed << std::setprecision(5) << top5_logits[s][k]
                    << ", \"hex\": \"" << float_to_hex(top5_logits[s][k]) << "\"}"
                    << (k + 1 < 5 ? ",\n" : "\n");
            }
            out << "      ]\n";
            out << "    }" << (s + 1 < std::min<size_t>(3, top5_ids.size()) ? ",\n" : "\n");
        }
        out << "  ]\n";
        out << "}\n";
        std::cout << "  Saved artifact: " << out_path << "\n";
    };

    if (!no_save_json) {
        save_json(output_dir + "/" + prompt_name + "-C0-run1.json", r1_tokens, r1_latencies, r1_top5_ids, r1_top5_logits, r1_ttft_ms, r1_decode_time_s);
        if (!single_run) {
            save_json(output_dir + "/" + prompt_name + "-C0-run2.json", r2_tokens, r2_latencies, r2_top5_ids, r2_top5_logits, r2_ttft_ms, r2_decode_time_s);
        }
    }

    std::cout << "\nTop-5 Logits of First 3 Generated Tokens:\n";
    for (size_t s = 0; s < std::min<size_t>(3, r1_top5_ids.size()); ++s) {
        std::cout << "  Token " << s << " (Selected ID " << r1_tokens[s] << "):\n";
        for (size_t k = 0; k < 5; ++k) {
            std::cout << "    [" << (k + 1) << "] ID " << std::setw(6) << r1_top5_ids[s][k]
                      << " = " << std::fixed << std::setprecision(5) << std::setw(10) << r1_top5_logits[s][k]
                      << " (" << float_to_hex(r1_top5_logits[s][k]) << ")\n";
        }
    }

    GgufDetokenizer detok(loader);
    if (detok.is_ready()) {
        std::cout << "\nDetokenized Output (Run 1, lookup-only GGUF vocab):\n";
        std::cout << detok.decode(r1_tokens) << "\n";
    } else {
        std::cout << "\nDetokenization skipped — tokenizer.ggml.tokens not mapped.\n";
    }

    if (has_expect_tokens) {
        evaluate_and_save_parity(expect_tokens_path, expect_approx, parity_out_path,
                                 r1_tokens, expected_tokens, r1_top5_ids, r1_top5_logits,
                                 &r1_parity_steps, detok.is_ready() ? &detok : nullptr);
    }

    std::cout << "[STATUS] PROMPT_TESTED\n";
    return 0;
}
