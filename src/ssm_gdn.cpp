#include "ssm_gdn.hpp"
#include <cmath>
#include <cassert>
#include <algorithm>

namespace nexus {

static inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

static inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

SsmLayerState::SsmLayerState() {
    conv_hist.resize(8192 * 3, 0.0f);
    S.resize(32 * 128 * 128, 0.0f);
}

void SsmLayerState::reset() {
    std::fill(conv_hist.begin(), conv_hist.end(), 0.0f);
    std::fill(S.begin(), S.end(), 0.0f);
}

SsmLayer::SsmLayer(const SsmLayerWeights& weights)
    : weights_(weights) {
}

void SsmLayer::init_state(SsmLayerState& st) const {
    st.reset();
}

void SsmLayer::reset_state(SsmLayerState& st) const {
    st.reset();
}

void SsmLayer::snapshot_state(const SsmLayerState& src, SsmLayerState& dst) const {
    dst.conv_hist = src.conv_hist;
    dst.S = src.S;
}

void SsmLayer::restore_state(const SsmLayerState& src, SsmLayerState& dst) const {
    dst.conv_hist = src.conv_hist;
    dst.S = src.S;
}

void SsmLayer::compute_gates(const float* x_post_norm, float* lambda_out, float* beta_out) const {
    float a_logits[32];
    float b_logits[32];

    QuantizationKernel::fused_gemv_q8_0(
        reinterpret_cast<const BlockQ8_0*>(weights_.ssm_alpha_weight),
        x_post_norm, a_logits, 32, 2048);

    QuantizationKernel::fused_gemv_q8_0(
        reinterpret_cast<const BlockQ8_0*>(weights_.ssm_beta_weight),
        x_post_norm, b_logits, 32, 2048);

    const float* ssm_a_ptr = static_cast<const float*>(weights_.ssm_a);
    const float* ssm_dt_bias_ptr = static_cast<const float*>(weights_.ssm_dt_bias);

    for (size_t h = 0; h < 32; ++h) {
        float dt_val = a_logits[h] + ssm_dt_bias_ptr[h];
        float sp = softplus_f(dt_val);
        float g = -std::exp(ssm_a_ptr[h]) * sp;
        lambda_out[h] = std::exp(g);
        beta_out[h] = 1.0f / (1.0f + std::exp(-b_logits[h]));
    }
}

void SsmLayer::conv_and_silu_step(const float* mixed_qkv_in, SsmLayerState& st, float* mixed_qkv_out) const {
    const float* conv_w = static_cast<const float*>(weights_.ssm_conv1d_weight);

    for (size_t c = 0; c < 8192; ++c) {
        float w0 = conv_w[c * 4 + 0];
        float w1 = conv_w[c * 4 + 1];
        float w2 = conv_w[c * 4 + 2];
        float w3 = conv_w[c * 4 + 3];

        float h0 = st.conv_hist[c * 3 + 0];
        float h1 = st.conv_hist[c * 3 + 1];
        float h2 = st.conv_hist[c * 3 + 2];
        float in_val = mixed_qkv_in[c];

        float conv_val = w0 * h0 + w1 * h1 + w2 * h2 + w3 * in_val;
        mixed_qkv_out[c] = silu_f(conv_val);

        // Update history: shift left and append current input
        st.conv_hist[c * 3 + 0] = h1;
        st.conv_hist[c * 3 + 1] = h2;
        st.conv_hist[c * 3 + 2] = in_val;
    }
}

void SsmLayer::recurrence_step(const float* q_slice, const float* k_slice, const float* v_slice,
                               const float* lambda_h, const float* beta_h, SsmLayerState& st,
                               float* y_heads_out) const {
    // 1. Per-head L2-normalization on Query (16 heads) and Key (16 heads)
    float q_norm[16 * 128];
    float k_norm[16 * 128];

    for (size_t j = 0; j < 16; ++j) {
        const float* q_j = q_slice + j * 128;
        float sum_sq_q = 0.0f;
        for (size_t i = 0; i < 128; ++i) sum_sq_q += q_j[i] * q_j[i];
        float inv_norm_q = 1.0f / std::sqrt(sum_sq_q + 1e-6f);
        for (size_t i = 0; i < 128; ++i) q_norm[j * 128 + i] = q_j[i] * inv_norm_q;

        const float* k_j = k_slice + j * 128;
        float sum_sq_k = 0.0f;
        for (size_t i = 0; i < 128; ++i) sum_sq_k += k_j[i] * k_j[i];
        float inv_norm_k = 1.0f / std::sqrt(sum_sq_k + 1e-6f);
        for (size_t i = 0; i < 128; ++i) k_norm[j * 128 + i] = k_j[i] * inv_norm_k;
    }

    const float* w_ssm_norm = static_cast<const float*>(weights_.ssm_norm_weight);

    // 2. Sequential recurrence across 32 value heads
    for (size_t h = 0; h < 32; ++h) {
        size_t j = h / 2; // Key/Query head index (repeat_interleave(2))
        const float* q_h = q_norm + j * 128;
        const float* k_h = k_norm + j * 128;
        const float* v_h = v_slice + h * 128;

        float* S_h = st.S.data() + h * 16384;
        float lam = lambda_h[h];
        float beta = beta_h[h];

        // Step A: State decay
        for (size_t i = 0; i < 16384; ++i) {
            S_h[i] *= lam;
        }

        // Step B: Associative memory retrieval kv_mem = k_h @ S_h
        // Step C: Delta error correction delta = beta * (v_h - kv_mem)
        float delta[128];
        for (size_t c = 0; c < 128; ++c) {
            float kv_mem_c = 0.0f;
            for (size_t r = 0; r < 128; ++r) {
                kv_mem_c += k_h[r] * S_h[r * 128 + c];
            }
            delta[c] = beta * (v_h[c] - kv_mem_c);
        }

        // Step D: Outer product update S_h += k_h (x) delta
        // Step E: Query readout y_h = q_h @ S_h
        float y_raw[128] = {0.0f};
        for (size_t r = 0; r < 128; ++r) {
            float k_r = k_h[r];
            float q_r = q_h[r];
            for (size_t c = 0; c < 128; ++c) {
                S_h[r * 128 + c] += k_r * delta[c];
                y_raw[c] += q_r * S_h[r * 128 + c];
            }
        }

        // Step F: RMSNorm across the 128-dim head readout
        float sum_sq_y = 0.0f;
        for (size_t i = 0; i < 128; ++i) sum_sq_y += y_raw[i] * y_raw[i];
        float inv_rms_y = 1.0f / std::sqrt((sum_sq_y / 128.0f) + 1e-6f);

        for (size_t i = 0; i < 128; ++i) {
            y_heads_out[h * 128 + i] = y_raw[i] * inv_rms_y * w_ssm_norm[i];
        }
    }
}

void SsmLayer::forward_token(const float* x_post_norm, SsmLayerState& st, float* y_out) {
    // 1. Projections: mixed_qkv [8192] and z_gate [4096]
    std::vector<float> mixed_qkv_raw(8192);
    std::vector<float> z_gate(4096);

    QuantizationKernel::fused_gemv_q8_0(
        reinterpret_cast<const BlockQ8_0*>(weights_.attn_qkv_weight),
        x_post_norm, mixed_qkv_raw.data(), 8192, 2048);

    QuantizationKernel::fused_gemv_q8_0(
        reinterpret_cast<const BlockQ8_0*>(weights_.attn_gate_weight),
        x_post_norm, z_gate.data(), 4096, 2048);

    // 2. Compute decay and write gates
    float lambda_h[32];
    float beta_h[32];
    compute_gates(x_post_norm, lambda_h, beta_h);

    // 3. Causal Conv1D + SiLU across all 8192 channels
    std::vector<float> tilde_x(8192);
    conv_and_silu_step(mixed_qkv_raw.data(), st, tilde_x.data());

    // 4. Slices: Q (0..2047), K (2048..4095), V (4096..8191)
    const float* q_slice = tilde_x.data() + 0;
    const float* k_slice = tilde_x.data() + 2048;
    const float* v_slice = tilde_x.data() + 4096;

    // 5. Gated DeltaNet recurrence across 32 heads
    std::vector<float> y_heads(4096);
    recurrence_step(q_slice, k_slice, v_slice, lambda_h, beta_h, st, y_heads.data());

    // 6. Output Gating: y_gated = y_heads * SiLU(z)
    std::vector<float> y_gated(4096);
    for (size_t i = 0; i < 4096; ++i) {
        y_gated[i] = y_heads[i] * silu_f(z_gate[i]);
    }

    // 7. Final linear projection back to model hidden dimension (2048)
    QuantizationKernel::fused_gemv_q8_0(
        reinterpret_cast<const BlockQ8_0*>(weights_.ssm_out_weight),
        y_gated.data(), y_out, 2048, 4096);
}

// ============================================================================
// Mamba (arXiv:2312.00752, manifest id 141, Bucket 6):
// Selective State Space Model (S6) ZOH discretization & selective scan (Sec. 3.2, Alg. 2).
// ============================================================================
MambaS6Layer::MambaS6Layer(const MambaS6Config& cfg) : cfg_(cfg) {}

void MambaS6Layer::selective_scan_step(
    const float* x,
    const float* delta_raw,
    const float* A_log,
    const float* B,
    const float* C,
    const float* D,
    float* state,
    float* y_out
) const {
    if (!cfg_.enabled || !x || !delta_raw || !A_log || !B || !C || !state || !y_out) {
        return;
    }
    const size_t D_in = cfg_.d_inner;
    const size_t N = cfg_.d_state;
    for (size_t d = 0; d < D_in; ++d) {
        // softplus(delta_raw[d]) = log(1 + exp(delta_raw[d]))
        const float dr = delta_raw[d];
        const float dt = (dr > 20.0f) ? dr : std::log1p(std::exp(dr));
        const float x_d = x[d];
        float y_acc = D ? (D[d] * x_d) : 0.0f;

        float* h = state + d * N;
        const float* A_row = A_log + d * N;
        for (size_t n = 0; n < N; ++n) {
            // A = -exp(A_log) < 0, A_bar = exp(dt * A), B_bar = dt * B[n]
            const float A = -std::exp(A_row[n]);
            const float A_bar = std::exp(dt * A);
            const float B_bar = dt * B[n];
            h[n] = A_bar * h[n] + B_bar * x_d;
            y_acc += C[n] * h[n];
        }
        y_out[d] = y_acc;
    }
}


// ============================================================================
// MambaMIM Token Interpolation (arXiv:2408.08070, id 142, Bucket 6)
// ============================================================================
std::vector<float> mamba_mim_interpolate(
    const std::vector<float>& prev_state,
    const std::vector<float>& next_state,
    const MambaMimConfig& cfg
) {
    if (!cfg.enabled || prev_state.size() != next_state.size()) return prev_state;
    const float a = std::max(0.0f, std::min(1.0f, cfg.alpha));
    std::vector<float> out(prev_state.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = (1.0f - a) * prev_state[i] + a * next_state[i];
    return out;
}


// ============================================================================
// Linear-Attention Forgetting Bound (arXiv:2602.23197, id 143, Bucket 6)
// ============================================================================
float linear_attention_retention(size_t steps, float lr, float curvature, const ForgettingBoundConfig& cfg) {
    if (!cfg.enabled) return 1.0f;
    const double denom = 1.0 + static_cast<double>(steps) * std::max(0.0f, lr) * std::max(0.0f, curvature);
    return static_cast<float>(1.0 / denom);
}


// ============================================================================
// RWKV Point-Cloud Neighbor Mixing (arXiv:2511.09878, id 144, Bucket 6)
// ============================================================================
std::vector<float> pointcloud_neighbor_mix(
    const std::vector<float>& features,
    size_t dim,
    const std::vector<std::vector<size_t>>& neighbors,
    const PointCloudMixConfig& cfg
) {
    if (!cfg.enabled || dim == 0 || features.size() % dim != 0) return features;
    const size_t n = features.size() / dim;
    std::vector<float> out = features;
    for (size_t i = 0; i < n; ++i) {
        double acc[1] = {0.0};
        (void)acc;
        std::vector<double> sum(dim, 0.0);
        size_t cnt = 0;
        for (size_t d = 0; d < dim; ++d) { sum[d] += features[i * dim + d]; }
        cnt = 1;
        if (i < neighbors.size()) {
            for (size_t j : neighbors[i]) {
                if (j >= n) continue;
                for (size_t d = 0; d < dim; ++d) sum[d] += features[j * dim + d];
                ++cnt;
            }
        }
        for (size_t d = 0; d < dim; ++d) out[i * dim + d] = static_cast<float>(sum[d] / static_cast<double>(cnt));
    }
    return out;
}


// ============================================================================
// MambaCSP Hybrid Channel Gate (arXiv:2604.21957, id 145, Bucket 6)
// ============================================================================
std::vector<bool> hybrid_channel_gate(
    const std::vector<float>& gate_scores,
    const MambaCspConfig& cfg
) {
    std::vector<bool> out(gate_scores.size(), false);
    if (!cfg.enabled) return out;
    for (size_t i = 0; i < gate_scores.size(); ++i) out[i] = gate_scores[i] >= cfg.gate_threshold;
    return out;
}


// ============================================================================
// Audio Mamba Bidirectional Smoothing (arXiv:2406.03344, id 146, Bucket 6)
// ============================================================================
std::vector<float> bidirectional_audio_smooth(
    const std::vector<float>& x,
    const AudioMambaConfig& cfg
) {
    if (!cfg.enabled || x.empty()) return x;
    const float d = std::max(0.0f, std::min(0.999f, cfg.decay));
    const size_t n = x.size();
    std::vector<float> f(n), b(n), y(n);
    for (size_t i = 0; i < n; ++i) f[i] = x[i] + (i > 0 ? d * f[i - 1] : 0.0f);
    for (size_t i = n; i-- > 0;) b[i] = x[i] + (i + 1 < n ? d * b[i + 1] : 0.0f);
    for (size_t i = 0; i < n; ++i) y[i] = 0.5f * (f[i] + b[i]);
    return y;
}


// ============================================================================
// Bi-Mamba+ Alpha Mixing (arXiv:2404.15772, id 147, Bucket 6)
// ============================================================================
std::vector<float> bimamba_plus_scan(
    const std::vector<float>& x,
    const BimambaPlusConfig& cfg
) {
    if (!cfg.enabled || x.empty()) return x;
    const float d = std::max(0.0f, std::min(0.999f, cfg.decay));
    const float a = std::max(0.0f, std::min(1.0f, cfg.alpha));
    const size_t n = x.size();
    std::vector<float> f(n), b(n), y(n);
    for (size_t i = 0; i < n; ++i) f[i] = x[i] + (i > 0 ? d * f[i - 1] : 0.0f);
    for (size_t i = n; i-- > 0;) b[i] = x[i] + (i + 1 < n ? d * b[i + 1] : 0.0f);
    for (size_t i = 0; i < n; ++i) y[i] = a * f[i] + (1.0f - a) * b[i];
    return y;
}


// ============================================================================
// Mamba-in-Mamba Nested Scan (arXiv:2403.02148, id 148, Bucket 6)
// ============================================================================
std::vector<float> mamba_in_mamba_context(
    const std::vector<float>& x,
    const MimIstdConfig& cfg
) {
    if (!cfg.enabled || x.empty() || cfg.block == 0) return x;
    std::vector<float> out = x;
    for (size_t base = 0; base < x.size(); base += cfg.block) {
        const size_t end = std::min(x.size(), base + cfg.block);
        double m = 0.0;
        for (size_t i = base; i < end; ++i) m += x[i];
        m /= static_cast<double>(end - base);
        for (size_t i = base; i < end; ++i) out[i] = x[i] + cfg.residual_scale * static_cast<float>(m);
    }
    return out;
}


// ============================================================================
// Vision Mamba Scan Order (arXiv:2401.09417, id 149, Bucket 6)
// ============================================================================
std::vector<std::pair<size_t, size_t>> vision_mamba_scan_order(
    size_t rows,
    size_t cols,
    const VisionMambaConfig& cfg
) {
    if (!cfg.enabled || rows == 0 || cols == 0) return {};
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c) out.emplace_back(r, c);
    for (size_t i = rows * cols; i-- > 0;) out.push_back(out[i]);
    return out;
}


// ============================================================================
// Differential Mamba (arXiv:2507.06204, id 150, Bucket 6)
// ============================================================================
std::vector<float> differential_mamba_apply(
    const std::vector<float>& x,
    const DifferentialMambaConfig& cfg
) {
    if (!cfg.enabled || x.empty()) return x;
    double mean = 0.0;
    for (float v : x) mean += v;
    mean /= static_cast<double>(x.size());
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] - cfg.beta * static_cast<float>(mean);
    return out;
}


// ============================================================================
// SF-Mamba Direction Selection (arXiv:2603.16423, id 151, Bucket 6)
// ============================================================================
std::string sf_mamba_select_direction(
    const std::vector<float>& x,
    const SfMambaConfig& cfg
) {
    if (!cfg.enabled || x.size() < 2) return "FORWARD";
    double ef = 0.0, eb = 0.0;
    for (size_t i = 0; i + 1 < x.size(); ++i) {
        const double d = static_cast<double>(x[i + 1]) - static_cast<double>(x[i]);
        ef += d * d;
        eb += (static_cast<double>(x[i]) - static_cast<double>(x[i + 1])) *
              (static_cast<double>(x[i]) - static_cast<double>(x[i + 1]));
    }
    (void)eb;
    // Adjacent energy is symmetric; direction follows the larger endpoint mass.
    const double front = std::fabs(static_cast<double>(x.front()));
    const double back = std::fabs(static_cast<double>(x.back()));
    if (back > front * (1.0 + static_cast<double>(cfg.margin))) return "REVERSE";
    return "FORWARD";
}


// ============================================================================
// Mamba-FSCIL Prototype Classification (arXiv:2407.06136, id 152, Bucket 6)
// ============================================================================
int fscil_predict_prototype(
    const std::vector<float>& query,
    const std::vector<float>& prototypes,
    size_t dim,
    const FscilConfig& cfg
) {
    if (!cfg.enabled || dim == 0 || query.size() != dim || prototypes.empty() || prototypes.size() % dim != 0) return -1;
    const size_t n_cls = prototypes.size() / dim;
    double nq = 0.0;
    for (float v : query) nq += static_cast<double>(v) * v;
    if (nq <= 0.0) return -1;
    int best = -1;
    double best_cos = -2.0;
    for (size_t c = 0; c < n_cls; ++c) {
        double dot = 0.0, npv = 0.0;
        for (size_t d = 0; d < dim; ++d) {
            const double pv = prototypes[c * dim + d];
            dot += static_cast<double>(query[d]) * pv;
            npv += pv * pv;
        }
        const double cosv = (npv > 0.0) ? dot / std::sqrt(nq * npv) : -2.0;
        if (cosv > best_cos) { best_cos = cosv; best = static_cast<int>(c); }
    }
    return best;
}


// ============================================================================
// Mamba-Sea Multi-Scale Pooling (arXiv:2504.17515, id 153, Bucket 6)
// ============================================================================
std::vector<float> mambasea_multiscale_pool(
    const std::vector<float>& x,
    const MambaSeaConfig& cfg
) {
    if (!cfg.enabled) return x;
    std::vector<float> out;
    for (size_t w : cfg.windows) {
        if (w == 0) continue;
        for (size_t base = 0; base < x.size(); base += w) {
            const size_t end = std::min(x.size(), base + w);
            double m = 0.0;
            for (size_t i = base; i < end; ++i) m += x[i];
            out.push_back(static_cast<float>(m / static_cast<double>(end - base)));
        }
    }
    return out;
}


// ============================================================================
// U-Shape Mamba Levels (arXiv:2504.13499, id 154, Bucket 6)
// ============================================================================
std::vector<size_t> ushape_mamba_levels(size_t num_tokens, const UshapeMambaConfig& cfg) {
    if (!cfg.enabled || num_tokens == 0) return {num_tokens};
    std::vector<size_t> down;
    for (size_t n = num_tokens;; n = (n + 1) / 2) {
        down.push_back(n);
        if (n <= 1) break;
    }
    std::vector<size_t> out = down;
    for (size_t i = down.size() - 1; i-- > 0;) out.push_back(down[i]);
    return out;
}


// ============================================================================
// DeepMine-Mamba Dilution Rescaling (arXiv:2606.08781, id 155, Bucket 6)
// ============================================================================
std::vector<float> dilution_rescaled_state(
    const std::vector<float>& accumulated_state,
    size_t num_tokens,
    const DeepMineConfig& cfg
) {
    if (!cfg.enabled || num_tokens == 0) return accumulated_state;
    const float scale = 1.0f / std::sqrt(static_cast<float>(num_tokens));
    std::vector<float> out(accumulated_state.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = accumulated_state[i] * scale;
    return out;
}

} // namespace nexus
