#pragma once

#include "nexus_common.hpp"
#include "quantization.hpp"
#include <vector>
#include <cstring>
#include <cstdint>

namespace nexus {

struct SsmLayerState {
    // Conv1D state ring/shift buffer: [8192 x 3] float32 history buffer (96.0 KiB)
    // Channel c maintains past 3 inputs: conv_hist[c * 3 + 0] = x[t-3], [c * 3 + 1] = x[t-2], [c * 3 + 2] = x[t-1]
    std::vector<float> conv_hist;

    // Recurrent state matrices: [32 heads x 128 x 128] float32 (2,048.0 KiB)
    // S[h * 16384 + r * 128 + c] maintains the associative state for head h
    std::vector<float> S;

    SsmLayerState();
    void reset();
};

struct SsmLayerWeights {
    const void* attn_norm_weight = nullptr;       // [2048] F32
    const void* attn_qkv_weight = nullptr;        // [2048, 8192] Q8_0
    const void* attn_gate_weight = nullptr;       // [2048, 4096] Q8_0
    const void* ssm_alpha_weight = nullptr;       // [2048, 32] Q8_0
    const void* ssm_beta_weight = nullptr;        // [2048, 32] Q8_0
    const void* ssm_conv1d_weight = nullptr;      // [4, 8192] F32
    const void* ssm_a = nullptr;                  // [32] F32
    const void* ssm_dt_bias = nullptr;            // [32] F32
    const void* ssm_norm_weight = nullptr;        // [128] F32
    const void* ssm_out_weight = nullptr;         // [4096, 2048] Q8_0
};

class SsmLayer {
public:
    explicit SsmLayer(const SsmLayerWeights& weights);

    // Caller-owned state lifecycle
    void init_state(SsmLayerState& st) const;
    void reset_state(SsmLayerState& st) const;

    // Snapshot and restore (memcpy-based, O(1) in sequence length, ESP-MTP ready)
    void snapshot_state(const SsmLayerState& src, SsmLayerState& dst) const;
    void restore_state(const SsmLayerState& src, SsmLayerState& dst) const;

    // Forward single token: x_post_norm (2048) -> y_out (2048)
    void forward_token(const float* x_post_norm, SsmLayerState& st, float* y_out);

    // Component-level routines for validation and gates
    void conv_and_silu_step(const float* mixed_qkv_in, SsmLayerState& st, float* mixed_qkv_out) const;
    void compute_gates(const float* x_post_norm, float* lambda_out, float* beta_out) const;
    void recurrence_step(const float* q_slice, const float* k_slice, const float* v_slice,
                         const float* lambda_h, const float* beta_h, SsmLayerState& st,
                         float* y_heads_out) const;

private:
    SsmLayerWeights weights_;
};

// Mamba (arXiv:2312.00752, manifest id 141, Bucket 6):
// Selective State Space Model (S6) ZOH discretization & selective scan (Sec. 3.2, Alg. 2).
struct MambaS6Config {
    bool enabled = false;   // Default-off
    size_t d_inner = 64;    // Inner channel dimension
    size_t d_state = 16;    // SSM state dimension N
};

class MambaS6Layer {
public:
    explicit MambaS6Layer(const MambaS6Config& cfg = MambaS6Config{});

    // Single-step selective scan:
    //   delta [d_inner] (pre-softplus), A_log [d_inner x d_state],
    //   B [d_state], C [d_state], D [d_inner], x [d_inner],
    //   state [d_inner x d_state] (updated in-place), y_out [d_inner].
    void selective_scan_step(
        const float* x,
        const float* delta_raw,
        const float* A_log,
        const float* B,
        const float* C,
        const float* D,
        float* state,
        float* y_out
    ) const;

    const MambaS6Config& config() const { return cfg_; }

private:
    MambaS6Config cfg_;
};


// MambaMIM: State Space Token Interpolation (arXiv:2408.08070, manifest id 142, Bucket 6):
// Masked-token state interpolation: an interpolated SSM state is the convex
// combination of its temporal neighbors (Sec. 3).
struct MambaMimConfig {
    bool enabled = false;  // Default-off
    float alpha = 0.5f;    // Weight on the next state
};

std::vector<float> mamba_mim_interpolate(
    const std::vector<float>& prev_state,
    const std::vector<float>& next_state,
    const MambaMimConfig& cfg
);


// Fine-Tuning Without Forgetting In-Context Learning (arXiv:2602.23197, manifest id 143, Bucket 6):
// Rational retention bound for linear attention after fine-tuning:
// retention = 1 / (1 + steps * lr * curvature) (Sec. 4).
struct ForgettingBoundConfig {
    bool enabled = false;  // Default-off
};

float linear_attention_retention(size_t steps, float lr, float curvature, const ForgettingBoundConfig& cfg);


// RWKV-PCSSC: RWKV for Point Cloud Semantic Scene Completion
// (arXiv:2511.09878, manifest id 144, Bucket 6):
// Spatial neighbor token mixing: each point feature is averaged with its
// k-NN spatial neighbors (WKV-style mixing over geometry) (Sec. 3).
struct PointCloudMixConfig {
    bool enabled = false;  // Default-off
};

std::vector<float> pointcloud_neighbor_mix(
    const std::vector<float>& features,  // [num_points x dim]
    size_t dim,
    const std::vector<std::vector<size_t>>& neighbors,
    const PointCloudMixConfig& cfg
);


// MambaCSP: Hybrid-Attention SSM for Channel State Prediction
// (arXiv:2604.21957, manifest id 145, Bucket 6):
// Per-channel hybrid gate: channels whose gate score clears the threshold
// take the SSM path, the rest take the attention path (Sec. 3).
struct MambaCspConfig {
    bool enabled = false;  // Default-off
    float gate_threshold = 0.5f;
};

std::vector<bool> hybrid_channel_gate(
    const std::vector<float>& gate_scores,
    const MambaCspConfig& cfg
);


// Audio Mamba: Bidirectional SSM for Audio (arXiv:2406.03344, manifest id 146, Bucket 6):
// Bidirectional exponential smoothing: forward and backward decayed
// accumulations are averaged, giving a symmetric non-causal context (Sec. 3).
struct AudioMambaConfig {
    bool enabled = false;  // Default-off
    float decay = 0.5f;
};

std::vector<float> bidirectional_audio_smooth(
    const std::vector<float>& x,
    const AudioMambaConfig& cfg
);


// Bi-Mamba+: Bidirectional Mamba for Time Series Forecasting
// (arXiv:2404.15772, manifest id 147, Bucket 6):
// Alpha-mixed bidirectional scan: forward and backward selective-scan
// states combine as alpha*fwd + (1-alpha)*bwd (Sec. 3).
struct BimambaPlusConfig {
    bool enabled = false;  // Default-off
    float alpha = 0.7f;    // Weight on the forward scan
    float decay = 0.5f;
};

std::vector<float> bimamba_plus_scan(
    const std::vector<float>& x,
    const BimambaPlusConfig& cfg
);


// MiM-ISTD: Mamba-in-Mamba for Infrared Small Target Detection
// (arXiv:2403.02148, manifest id 148, Bucket 6):
// Nested coarse-to-fine scan: block-average the sequence (outer Mamba),
// then add the upsampled coarse context back to the fine tokens (inner) (Sec. 3).
struct MimIstdConfig {
    bool enabled = false;  // Default-off
    size_t block = 2;
    float residual_scale = 0.5f;
};

std::vector<float> mamba_in_mamba_context(
    const std::vector<float>& x,
    const MimIstdConfig& cfg
);


// Vision Mamba: Bidirectional State Space for Visual Representation
// (arXiv:2401.09417, manifest id 149, Bucket 6):
// Bidirectional 2D scan order: row-major forward order followed by its
// exact reverse (Sec. 3).
struct VisionMambaConfig {
    bool enabled = false;  // Default-off
};

std::vector<std::pair<size_t, size_t>> vision_mamba_scan_order(
    size_t rows,
    size_t cols,
    const VisionMambaConfig& cfg
);


// Differential Mamba (arXiv:2507.06204, manifest id 150, Bucket 6):
// Differential common-mode cancellation: y = x - beta * mean(x), removing
// the shared component that dominates SSM states (Sec. 3).
struct DifferentialMambaConfig {
    bool enabled = false;  // Default-off
    float beta = 1.0f;
};

std::vector<float> differential_mamba_apply(
    const std::vector<float>& x,
    const DifferentialMambaConfig& cfg
);


// SF-Mamba: Rethinking SSM for Vision (arXiv:2603.16423, manifest id 151, Bucket 6):
// Single-direction scan selection: compute forward and backward adjacent
// energy; choose REVERSE only when backward energy exceeds forward by the
// margin, else FORWARD (Sec. 3).
struct SfMambaConfig {
    bool enabled = false;  // Default-off
    float margin = 0.1f;   // Relative margin to switch direction
};

std::string sf_mamba_select_direction(
    const std::vector<float>& x,
    const SfMambaConfig& cfg
);


// Mamba-FSCIL: Selective SSM for Few-Shot Class-Incremental Learning
// (arXiv:2407.06136, manifest id 152, Bucket 6):
// Prototype classification over SSM embeddings: predict the class whose
// prototype has maximal cosine similarity with the query (Sec. 3).
struct FscilConfig {
    bool enabled = false;  // Default-off
};

int fscil_predict_prototype(
    const std::vector<float>& query,
    const std::vector<float>& prototypes,  // [num_classes x dim]
    size_t dim,
    const FscilConfig& cfg
);


// Mamba-Sea: Global-to-Local Sequence Augmentation (arXiv:2504.17515, manifest id 153, Bucket 6):
// Multi-scale (global-to-local) mean pooling concatenated into one
// augmented descriptor (Sec. 3).
struct MambaSeaConfig {
    bool enabled = false;  // Default-off
    std::vector<size_t> windows = {4, 2};  // Window sizes, global first
};

std::vector<float> mambasea_multiscale_pool(
    const std::vector<float>& x,
    const MambaSeaConfig& cfg
);


// U-Shape Mamba: SSM for Faster Diffusion (arXiv:2504.13499, manifest id 154, Bucket 6):
// U-shaped scale path: token counts halve down to the bottleneck then
// mirror back up, excluding the duplicated bottleneck (Sec. 3).
struct UshapeMambaConfig {
    bool enabled = false;  // Default-off
};

std::vector<size_t> ushape_mamba_levels(size_t num_tokens, const UshapeMambaConfig& cfg);


// DeepMine-Mamba: Mitigating Information Dilution (arXiv:2606.08781, manifest id 155, Bucket 6):
// Dilution correction: a state accumulated over t tokens is rescaled by
// 1/sqrt(t) so per-token signal magnitude does not wash out (Sec. 3).
struct DeepMineConfig {
    bool enabled = false;  // Default-off
};

std::vector<float> dilution_rescaled_state(
    const std::vector<float>& accumulated_state,
    size_t num_tokens,
    const DeepMineConfig& cfg
);

} // namespace nexus
