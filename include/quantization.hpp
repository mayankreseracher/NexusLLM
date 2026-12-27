#pragma once

#include "nexus_common.hpp"
#include <random>

namespace nexus {

// Quantization block for GGUF Q4_0: 32 values per block
struct BlockQ4_0 {
    uint16_t d;        // FP16 scale delta
    uint8_t qs[16];    // 32 4-bit nibbles
};

// Quantization block for GGUF Q8_0: 32 values per block
struct BlockQ8_0 {
    uint16_t d;        // FP16 scale delta
    int8_t qs[32];     // 32 signed 8-bit integers
};

// Quantization block for INT8: 32 values per block
struct BlockINT8 {
    float scale;
    int8_t qs[32];
};

// 256 values per block for k-quants
constexpr size_t QK_K = 256;

// Quantization block for GGUF Q5_K: 256 values per block
// 2-byte scale delta (FP16), 2-byte min delta (FP16), 12-byte sub-block scales/mins, 32-byte high bits (qh), 128-byte low nibbles (qs)
// Total size: 176 bytes
struct BlockQ5_K {
    uint16_t d;           // super-block scale (fp16)
    uint16_t dmin;        // super-block min (fp16)
    uint8_t scales[12];   // 16 6-bit scales and 16 6-bit mins packed into 12 bytes
    uint8_t qh[32];       // 256 1-bit high quant values
    uint8_t qs[QK_K / 2]; // 256 4-bit low quant values (128 bytes)
};

// Quantization block for GGUF Q6_K: 256 values per block
// 128-byte low 4 bits (ql), 64-byte high 2 bits (qh), 16-byte signed scales (scales), 2-byte scale delta (d)
// Total size: 210 bytes
struct BlockQ6_K {
    uint8_t ql[QK_K / 2];   // 256 4-bit low quant values
    uint8_t qh[QK_K / 4];   // 256 2-bit high quant values
    int8_t scales[QK_K / 16];// 16 8-bit sub-block scales
    uint16_t d;             // super-block scale (fp16)
};

// AWQ / GPTQ packed group
struct BlockAWQ_G128 {
    float scale;
    float zero;
    uint32_t packed_weights[16]; // 128 4-bit weights
};

// 32 values per block for MXFP4 (OCP Microscaling Formats FP4, GGML Type 39)
constexpr size_t QK_MXFP4 = 32;

#pragma pack(push, 1)
struct BlockMXFP4 {
    uint8_t e;                // 8-bit shared scale (E8M0 format)
    uint8_t qs[QK_MXFP4 / 2]; // 16 bytes of packed 4-bit E2M1 values (32 elements)
};
#pragma pack(pop)
static_assert(sizeof(BlockMXFP4) == 17, "BlockMXFP4 must be exactly 17 bytes");

// GPTQ (arXiv:2210.17323, manifest id 46, Bucket 2):
// Column-by-column Optimal Brain Quantization with Hessian-inverse error compensation (Alg. 1, Sec. 3).
struct GptqConfig {
    bool enabled = false;        // Default-off
    int bits = 4;                // Quantization bitwidth
    float damp_percent = 0.01f;  // Hessian diagonal damping
};

// QuaRot (arXiv:2404.00456, manifest id 47, Bucket 2):
// Outlier-free 4-bit inference via randomized Hadamard rotation (Sec. 2-3).
struct QuaRotConfig {
    bool enabled = false;        // Default-off
    int bits = 4;                // 4-bit symmetric quantization
};

// SpinQuant (arXiv:2405.16406, manifest id 70, Bucket 2):
// Learned orthogonal rotation (Cayley/Givens) to minimize low-bit quantization error (Sec. 3).
struct SpinQuantConfig {
    bool enabled = false;        // Default-off
    int bits = 4;                // Target bitwidth
    int steps = 25;              // Optimization steps
    float lr = 0.05f;            // Rotation step size
};

// KurTail (arXiv:2503.01483, manifest id 69, Bucket 2):
// Kurtosis-guided outlier clipping for low-bit LLM quantization (Sec. 3).
struct KurTailConfig {
    bool enabled = false;             // Default-off
    int bits = 4;                     // Target bitwidth
    float kurtosis_threshold = 3.5f;  // Heavy-tail threshold
    float clip_ratio = 0.5f;          // Clipping factor applied when kurtosis > threshold
};

// ButterflyQuant (arXiv:2509.09679, manifest id 57, Bucket 2):
// Orthogonal butterfly Givens-network transform + low-bit quantization (Sec. 3).
struct ButterflyQuantConfig {
    bool enabled = false;  // Default-off
    int bits = 4;          // Target bitwidth
    float angle = 0.785398f; // pi/4 butterfly mixing angle
};

// Minimize Quantization Output Error with Bias Compensation (arXiv:2404.01892, manifest id 53, Bucket 2):
// Activation-weighted bias compensation for unbiased quantized linear outputs (Sec. 3).
struct BiasCompQuantConfig {
    bool enabled = false;  // Default-off
    int bits = 4;          // Target bitwidth
};

// CoreQ (arXiv:2602.05902, manifest id 51, Bucket 2):
// Mismatch-corrected successive rounding for LLM quantization (Sec. 3).
struct CoreQConfig {
    bool enabled = false;  // Default-off
    int bits = 4;          // Target bitwidth
    int num_rounds = 2;    // Successive refinement rounds
};

// MosaicQuant (arXiv:2606.15652, manifest id 64, Bucket 2):
// Inlier-outlier disaggregation for unified 4-bit LLM quantization (Sec. 3).
struct MosaicQuantConfig {
    bool enabled = false;        // Default-off
    int bits = 4;                // Inlier bitwidth
    float outlier_ratio = 0.1f;  // Fraction of top-magnitude channels kept in FP32
};

// SpectrumQuant (arXiv:2610.20303, manifest id 58, Bucket 2):
// Spectral variance alignment + orthogonal rotation for low-bit quantization (Sec. 3).
struct SpectrumQuantConfig {
    bool enabled = false;  // Default-off
    int bits = 4;          // Target bitwidth
};

// BTC-LLM (arXiv:2506.12040, manifest id 62, Bucket 2):
// Sub-1-bit LLM quantization via binary codebook matching (Sec. 3).
struct BtcLlmConfig {
    bool enabled = false;    // Default-off
    size_t block_size = 4;   // Block size for sub-1-bit codebook lookup
};

// WINDQuant (arXiv:2605.26660, manifest id 61, Bucket 2):
// Global mixed-precision bitwidth allocation ({2, 4, 8}-bit) under avg_bits budget (Sec. 3).
struct WINDQuantConfig {
    bool enabled = false;    // Default-off
    float avg_bits = 4.0f;   // Global average bitwidth budget
};

// FP4 Quantization (arXiv:2501.17116, manifest id 54, Bucket 2):
// Block-scaled E2M1 FP4 quantization & dequantization (Sec. 3).
struct FP4Config {
    bool enabled = false;    // Default-off
    size_t block_size = 16;  // Block size for FP4 scaling
};

// WUSH (arXiv:2512.00956, manifest id 50, Bucket 2):
// Weighted/scaled Hadamard adaptive transform for low-bit quantization (Sec. 3).
struct WushConfig {
    bool enabled = false;  // Default-off
    int bits = 4;          // Target bitwidth
};

class QuantizationKernel {
public:
    // Helper: Convert FP16 uint16_t to FP32 float
    static inline float fp16_to_fp32(uint16_t h) {
        uint32_t sign = (h & 0x8000) << 16;
        uint32_t exp = (h & 0x7c00) >> 10;
        uint32_t mant = h & 0x03ff;

        if (exp == 0) {
            if (mant == 0) {
                float out;
                std::memcpy(&out, &sign, 4);
                return out;
            }
            // Subnormal FP16: val = mant * 2^(-24)
            float out = static_cast<float>(mant) * (1.0f / 16777216.0f);
            if (h & 0x8000) out = -out;
            return out;
        }
        if (exp == 0x1f) {
            return 0.0f; // Inf/NaN simplified
        }
        uint32_t val = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        float out;
        std::memcpy(&out, &val, 4);
        return out;
    }

    // Helper: Convert FP32 float to FP16 uint16_t (IEEE 754 software implementation)
    static inline uint16_t fp32_to_fp16(float f) {
        uint32_t x;
        std::memcpy(&x, &f, sizeof(float));
        uint32_t sign = (x >> 16) & 0x8000;
        int32_t exp = static_cast<int32_t>((x >> 23) & 0xff) - 127 + 15;
        uint32_t mant = x & 0x7fffff;

        if (exp <= 0) {
            if (exp < -10) return static_cast<uint16_t>(sign);
            mant = (mant | 0x800000) >> (1 - exp);
            return static_cast<uint16_t>(sign | ((mant + 0x1000) >> 13));
        } else if (exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7c00); // Saturation / Inf
        }
        return static_cast<uint16_t>(sign | (exp << 10) | ((mant + 0x1000) >> 13));
    }

    // Helper: Convert BFloat16 uint16_t to FP32 float
    static inline float bf16_to_fp32(uint16_t b) {
        uint32_t bits = static_cast<uint32_t>(b) << 16;
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(float));
        return out;
    }

    // Helper: Convert FP32 float to BFloat16 uint16_t (round-to-nearest-even)
    static inline uint16_t fp32_to_bf16(float f) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(float));
        if ((bits & 0x7fffffffU) > 0x7f800000U) {
            return static_cast<uint16_t>((bits >> 16) | 0x0040U);
        }
        uint32_t rounding_bias = 0x00007fffU + ((bits >> 16) & 1U);
        return static_cast<uint16_t>((bits + rounding_bias) >> 16);
    }

    // Dequantize INT4 AWQ packed array into float32
    static void dequantize_int4_awq(const uint32_t* packed, 
                                   const float* scales, 
                                   const float* zeros, 
                                   float* output, 
                                   size_t count, 
                                   size_t group_size = 128);

    // Dequantize GGUF Q4_0 into float32
    static void dequantize_gguf_q4_0(const BlockQ4_0* blocks, 
                                    float* output, 
                                    size_t num_blocks);

    // Dequantize FP8 (E4M3) into float32
    static void dequantize_fp8_e4m3(const uint8_t* input, 
                                   float* output, 
                                   size_t count, 
                                   float scale = 1.0f);

    // Dequantize INT8 symmetric into float32
    static void dequantize_int8(const int8_t* input, 
                               float* output, 
                               size_t count, 
                               float scale);

    // High-performance Fused Quantized GEMV (Matrix-Vector multiplication)
    // Computes y = W * x directly from quantized weights W
    static void fused_gemv_int4(const uint32_t* W_packed, 
                               const float* x, 
                               const float* scales, 
                               const float* zeros, 
                               float* y, 
                               size_t rows, 
                               size_t cols, 
                               size_t group_size = 128);

    static void fused_gemv_fp8(const uint8_t* W_fp8, 
                              const float* x, 
                              float* y, 
                              size_t rows, 
                              size_t cols, 
                              float weight_scale = 1.0f);

    // GGUF Q4_0, Q8_0, and FP16 Fused GEMV kernels
    static void fused_gemv_q4_0(const BlockQ4_0* W_q4,
                                const float* x,
                                float* y,
                                size_t rows,
                                size_t cols);

    static void fused_gemv_q8_0(const BlockQ8_0* W_q8,
                                const float* x,
                                float* y,
                                size_t rows,
                                size_t cols);

    static void fused_gemv_fp16(const uint16_t* W_fp16,
                                const float* x,
                                float* y,
                                size_t rows,
                                size_t cols);

    static void fused_gemv_bf16(const uint16_t* W_bf16,
                                const float* x,
                                float* y,
                                size_t rows,
                                size_t cols);

    // GGUF Q5_K and Q6_K Fused GEMV and Dequantization kernels
    static void dequantize_gguf_q5_k(const BlockQ5_K* blocks,
                                     float* output,
                                     size_t num_blocks);

    static void dequantize_gguf_q6_k(const BlockQ6_K* blocks,
                                     float* output,
                                     size_t num_blocks);

    static void fused_gemv_q5_k(const BlockQ5_K* W_q5_k,
                                const float* x,
                                float* y,
                                size_t rows,
                                size_t cols);

    static void fused_gemv_q6_k(const BlockQ6_K* W_q6_k,
                                const float* x,
                                float* y,
                                size_t rows,
                                size_t cols);

    // Helper: Convert E8M0 scale byte to FP32 multiplier (half-scaled representation)
    static inline float e8m0_to_fp32_half(uint8_t x) {
        uint32_t bits;
        if (x < 2) {
            bits = static_cast<uint32_t>(0x00200000) << x; // 0x00200000 = 2^(-128)
        } else {
            bits = static_cast<uint32_t>(x - 1) << 23;
        }
        float res;
        std::memcpy(&res, &bits, sizeof(res));
        return res;
    }

    // Scalar reference dequantizer for MXFP4 (GGML Type 39)
    // k must be a multiple of QK_MXFP4 (32)
    static void dequantize_row_mxfp4(const BlockMXFP4* x, float* y, size_t k);

    // Fused MXFP4 GEMV (AVX2+FMA SSSE3 LUT + scalar fallback)
    static void fused_gemv_mxfp4(const BlockMXFP4* W_mxfp4,
                                 const float* x,
                                 float* y,
                                 size_t rows,
                                 size_t cols);

    // Verified reference dequantizer for GGUF Q8_0 (GGML Type 8, 32 elements per block, 34 bytes)
    // k must be a multiple of 32
    static void dequantize_row_q8_0(const BlockQ8_0* x, float* y, size_t k);

    static std::vector<float> gptq_quantize_row(
        const std::vector<float>& weights,
        const std::vector<float>& hessian,
        const GptqConfig& cfg = GptqConfig{}
    );

    // QuaRot (arXiv:2404.00456, manifest id 47, Bucket 2):
    // Rotate (w, x) by randomized Hadamard H, quantize both to `cfg.bits`, and return quantized dot product.
    static float quarot_rotated_dot(
        const std::vector<float>& w,
        const std::vector<float>& x,
        const std::vector<int8_t>& signs,
        const QuaRotConfig& cfg = QuaRotConfig{}
    );

    // SpinQuant (arXiv:2405.16406, manifest id 70, Bucket 2):
    // Learn an orthogonal rotation R [d x d] minimizing 4-bit quantization MSE on `x`.
    static std::vector<float> spinquant_optimize_rotation(
        const std::vector<float>& x,
        const SpinQuantConfig& cfg = SpinQuantConfig{}
    );

    // KurTail (arXiv:2503.01483, manifest id 69, Bucket 2):
    // Compute kurtosis and apply kurtosis-guided clipping + symmetric quantization.
    static float compute_kurtosis(const std::vector<float>& x);
    static std::vector<float> kurtail_quantize(
        const std::vector<float>& x,
        const KurTailConfig& cfg = KurTailConfig{}
    );

    // ButterflyQuant (arXiv:2509.09679, manifest id 57, Bucket 2):
    // Apply O(d log d) orthogonal butterfly transform and symmetric quantization.
    static std::vector<float> butterfly_transform(
        const std::vector<float>& x,
        const ButterflyQuantConfig& cfg
    );
    static std::vector<float> butterfly_quantize(
        const std::vector<float>& x,
        const ButterflyQuantConfig& cfg
    );

    // Minimize Quantization Output Error with Bias Compensation (arXiv:2404.01892, manifest id 53, Bucket 2):
    // Compute bias compensation delta_b = (w - q(w)) . mean_x.
    static float compute_bias_compensation(
        const std::vector<float>& w,
        const std::vector<float>& mean_x,
        const BiasCompQuantConfig& cfg,
        std::vector<float>& q_w_out
    );

    // CoreQ (arXiv:2602.05902, manifest id 51, Bucket 2):
    // Mismatch-corrected successive rounding reducing dot-product output error.
    static std::vector<float> coreq_successive_round(
        const std::vector<float>& w,
        const std::vector<float>& x,
        const CoreQConfig& cfg
    );

    // MosaicQuant (arXiv:2606.15652, manifest id 64, Bucket 2):
    // Disaggregate top-magnitude outliers (FP32) from 4-bit quantized inliers.
    static std::vector<float> mosaic_quantize(
        const std::vector<float>& x,
        const MosaicQuantConfig& cfg
    );

    // SpectrumQuant (arXiv:2610.20303, manifest id 58, Bucket 2):
    // Normalize by channel_scales, quantize, and rescale back.
    static std::vector<float> spectrum_align_quantize(
        const std::vector<float>& x,
        const std::vector<float>& channel_scales,
        const SpectrumQuantConfig& cfg
    );

    // BTC-LLM (arXiv:2506.12040, manifest id 62, Bucket 2):
    // Quantize weight blocks to nearest scaled binary codebook entry.
    static std::vector<float> btc_sub1bit_quantize(
        const std::vector<float>& w,
        const std::vector<std::vector<float>>& binary_codebook,
        const BtcLlmConfig& cfg
    );

    // WINDQuant (arXiv:2605.26660, manifest id 61, Bucket 2):
    // Allocate {2, 4, 8}-bit precision per layer within global avg_bits budget.
    static std::vector<int> windquant_allocate_layer_bits(
        const std::vector<float>& layer_sensitivities,
        const WINDQuantConfig& cfg
    );

    // FP4 Quantization (arXiv:2501.17116, manifest id 54, Bucket 2):
    // Block-scaled E2M1 FP4 quantization & dequantization.
    static std::vector<float> fp4_e2m1_quantize(
        const std::vector<float>& x,
        const FP4Config& cfg
    );

    // WUSH (arXiv:2512.00956, manifest id 50, Bucket 2):
    // Apply diagonal scaling + FWHT, quantize, and invert.
    static std::vector<float> wush_adaptive_quantize(
        const std::vector<float>& x,
        const std::vector<float>& diag_scales,
        const std::vector<int8_t>& signs,
        const WushConfig& cfg
    );
};

// ============================================================================
// TurboQuant (Paper #3, arXiv:2504.19874) - 2-bit + 1-bit QJL Representation
// Pure kernels + numerics (Step 1: Storage neutral, flag-gated default OFF)
// ============================================================================

template <size_t HeadDim = 128>
struct alignas(16) TurboQuantTokenVector {
    static constexpr size_t HEAD_DIM = HeadDim;
    static constexpr size_t COARSE_BYTES = HeadDim / 4;  // 2-bit codebook indices (4 per byte)
    static constexpr size_t QJL_BYTES = HeadDim / 8;     // 1-bit residual signs (8 per byte)

    uint8_t q_coarse[COARSE_BYTES];  // 2-bit codebook indices
    uint8_t q_qjl[QJL_BYTES];        // 1-bit residual signs
    float   key_norm = 0.0f;         // pre-rotation L2 norm
    float   residual_norm = 0.0f;    // residual L2 norm gamma = ||r||_2
};

using TurboQuantTokenVector128 = TurboQuantTokenVector<128>;
using TurboQuantTokenVector64 = TurboQuantTokenVector<64>;

// Model-level TurboQuant Configuration (Sign Seeds owned by model, never per-block)
struct TurboQuantConfig {
    size_t num_layers = 0;
    size_t num_heads = 0;
    size_t head_dim = 128;
    uint64_t master_seed = 1337;
    std::vector<uint64_t> sign_seeds;
    std::vector<std::vector<int8_t>> signs;
    std::vector<uint64_t> proj_seeds;
    std::vector<std::vector<int8_t>> proj_signs;
    bool enabled = false;

    void init(size_t layers, size_t heads, size_t dim, uint64_t seed = 1337) {
        num_layers = layers;
        num_heads = heads;
        head_dim = dim;
        master_seed = seed;
        size_t total = num_layers * num_heads;
        sign_seeds.resize(total);
        signs.resize(total, std::vector<int8_t>(head_dim));
        proj_seeds.resize(total);
        proj_signs.resize(total, std::vector<int8_t>(head_dim));

        std::mt19937_64 master_rng(master_seed);
        for (size_t i = 0; i < total; ++i) {
            sign_seeds[i] = master_rng();
            std::mt19937_64 head_rng(sign_seeds[i]);
            for (size_t d = 0; d < head_dim; ++d) {
                signs[i][d] = (head_rng() & 1) ? 1 : -1;
            }
        }
        for (size_t i = 0; i < total; ++i) {
            proj_seeds[i] = master_rng();
            std::mt19937_64 proj_rng(proj_seeds[i]);
            for (size_t d = 0; d < head_dim; ++d) {
                proj_signs[i][d] = (proj_rng() & 1) ? 1 : -1;
            }
        }
    }

    const int8_t* get_signs(size_t layer, size_t head) const {
        size_t idx = layer * num_heads + head;
        return (idx < signs.size()) ? signs[idx].data() : nullptr;
    }

    const int8_t* get_proj_signs(size_t layer, size_t head) const {
        size_t idx = layer * num_heads + head;
        return (idx < proj_signs.size()) ? proj_signs[idx].data() : nullptr;
    }

    // Phase 5 Step 3 Design Decision 4: Structural tracking of query-side rotations
    mutable std::atomic<uint64_t> query_rotation_count{0};

    TurboQuantConfig() = default;
    TurboQuantConfig(const TurboQuantConfig& other) {
        num_layers = other.num_layers;
        num_heads = other.num_heads;
        head_dim = other.head_dim;
        master_seed = other.master_seed;
        sign_seeds = other.sign_seeds;
        signs = other.signs;
        proj_seeds = other.proj_seeds;
        proj_signs = other.proj_signs;
        enabled = other.enabled;
        query_rotation_count.store(other.query_rotation_count.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }
    TurboQuantConfig& operator=(const TurboQuantConfig& other) {
        if (this != &other) {
            num_layers = other.num_layers;
            num_heads = other.num_heads;
            head_dim = other.head_dim;
            master_seed = other.master_seed;
            sign_seeds = other.sign_seeds;
            signs = other.signs;
            proj_seeds = other.proj_seeds;
            proj_signs = other.proj_signs;
            enabled = other.enabled;
            query_rotation_count.store(other.query_rotation_count.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        return *this;
    }

    void reset_query_rotation_count() const { query_rotation_count.store(0, std::memory_order_relaxed); }
    uint64_t get_query_rotation_count() const { return query_rotation_count.load(std::memory_order_relaxed); }
};

// Fast Walsh-Hadamard Transform (FWHT) randomized rotation: R = (1/sqrt(d)) * H * D
// In-place, O(d log d), strictly orthonormal (R^T R = I)
void fwht_rotate(float* vec, size_t head_dim, const int8_t* signs);

// TurboQuant Quantize Key (pure functions)
TurboQuantTokenVector128 turboquant_quantize_key_128(
    const float* key_fp32,
    const int8_t* signs,
    const int8_t* proj_signs = nullptr
);

TurboQuantTokenVector64 turboquant_quantize_key_64(
    const float* key_fp32,
    const int8_t* signs,
    const int8_t* proj_signs = nullptr
);

// TurboQuant Dequantize-Dot Kernel (pure functions)
// Evaluates: coarse dot + QJL real-valued random projection correction
float turboquant_dot_128(
    const float* query_rotated_fp32,
    const TurboQuantTokenVector128& packed,
    const int8_t* proj_signs = nullptr
);

float turboquant_dot_64(
    const float* query_rotated_fp32,
    const TurboQuantTokenVector64& packed,
    const int8_t* proj_signs = nullptr
);

// Precomputed query transform overloads per Phase 5 Step 3 Design Decision 4:
// Evaluates dot product where q_rot and s_y (S * q_rot) are computed once per (layer, head)
float turboquant_dot_128(
    const float* query_rotated_fp32,
    const float* query_projected_fp32,
    const TurboQuantTokenVector128& packed
);

float turboquant_dot_64(
    const float* query_rotated_fp32,
    const float* query_projected_fp32,
    const TurboQuantTokenVector64& packed
);

// Less Random, More Incoherent: Greedy Hadamard Alignment for LLM Quantization
// (arXiv:2612.01389, manifest id 49, Bucket 2): greedy sign-flip alignment minimizing L_inf.
struct GreedyHadamardConfig {
    bool enabled = false;  // Default-off
    size_t max_iters = 4;  // Greedy coordinate-descent passes
};

bool greedy_hadamard_align(
    std::vector<float>& x,
    const GreedyHadamardConfig& cfg
);

// The Geometry of LLM Quantization: GPTQ as Babai's Nearest Plane Algorithm
// (arXiv:2507.18553, manifest id 52, Bucket 2): back-substitution nearest-plane rounding.
struct BabaiGPTQConfig {
    bool enabled = false;  // Default-off
    int bits = 4;          // Symmetric bitwidth in [2, 8]
};

std::vector<float> babai_nearest_plane_quantize(
    const std::vector<float>& w,
    const std::vector<float>& upper_tri_R,
    const BabaiGPTQConfig& cfg
);

// REAL-Q: E2E LLM Quantization via Dynamic Gradient Descent (arXiv:2609.00049, manifest id 55, Bucket 2):
// Dynamic gradient-descent optimization of quantization scale factor.
struct RealQConfig {
    bool enabled = false;  // Default-off
    int bits = 4;          // Symmetric bitwidth in [2, 8]
    float lr = 0.05f;      // Gradient descent learning rate
    size_t steps = 20;     // Optimization steps
};

float realq_optimize_scale(
    const std::vector<float>& w,
    const RealQConfig& cfg
);


// Systematic Characterization of LLM Quantization (arXiv:2508.16712, manifest id 56, Bucket 2):
// Performance/energy/quality characterization: per-bitwidth reconstruction
// error (MSE) and efficiency-penalized operating-point selection (Sec. 4).
struct QuantCharConfig {
    bool enabled = false;  // Default-off
    std::vector<int> bits_list = {2, 3, 4, 8};
    float bits_penalty = 0.0f;  // Weight on bitwidth in the selection score
};

std::vector<double> quant_characterization_errors(
    const std::vector<float>& w,
    const QuantCharConfig& cfg
);

int quant_characterization_select_bits(
    const std::vector<float>& w,
    const QuantCharConfig& cfg
);


// Exploiting LLM Quantization (arXiv:2405.18137, manifest id 59, Bucket 2):
// Exploit outlier channels: channels whose peak magnitude dominates the mean
// peak receive extra bits, the rest keep the base bitwidth (Sec. 3).
struct ExploitOutlierConfig {
    bool enabled = false;  // Default-off
    int base_bits = 4;
    int extra_bits = 2;
    float outlier_ratio = 2.0f;
};

std::vector<int> exploit_outlier_channel_bits(
    const std::vector<float>& w,
    size_t channels,
    const ExploitOutlierConfig& cfg
);


// Training-Free Progressive LLM Quantization via Gaussian-Motivated
// Residual-Sign (arXiv:2611.31089, manifest id 60, Bucket 2):
// Progressively quantize the residual with sign steps scaled by mean
// magnitude; each stage strictly reduces reconstruction error (Sec. 3).
struct ProgressiveResidualConfig {
    bool enabled = false;  // Default-off
    size_t stages = 3;
};

std::vector<float> progressive_residual_sign_quantize(
    const std::vector<float>& w,
    const ProgressiveResidualConfig& cfg
);


// SBVR: Summation of BitVector Representation (arXiv:2509.18172, manifest id 63, Bucket 2):
// Represent quantized weights as a sum of bit-planes; reconstruction is the
// weighted sum of the planes (Sec. 3).
struct SbvrConfig {
    bool enabled = false;  // Default-off
    int bits = 8;
};

std::vector<std::vector<int>> sbvr_bitplanes(
    const std::vector<float>& w,
    const SbvrConfig& cfg
);


// Activation Denoising: A Robustness View on Parallel vs Sequential
// Quantization (arXiv:2610.07522, manifest id 65, Bucket 2):
// Soft-threshold denoising of activations removes sub-noise magnitudes
// before quantization (Sec. 3).
struct ActivationDenoiseConfig {
    bool enabled = false;  // Default-off
    float noise_sigma = 0.1f;
};

std::vector<float> activation_denoise(
    const std::vector<float>& x,
    const ActivationDenoiseConfig& cfg
);


// Beyond Local Reconstruction: Geometry-Preserving Output Alignment for
// Binary LLM Quantization (arXiv:2512.21651, manifest id 66, Bucket 2):
// Binary weights alpha*sign(w) with alpha least-squares aligned to w so the
// output direction (geometry) is preserved exactly (Sec. 3).
struct GeometryPreservingConfig {
    bool enabled = false;  // Default-off
};

std::vector<float> geometry_preserving_binary_quantize(
    const std::vector<float>& w,
    const GeometryPreservingConfig& cfg
);


// Influence-Inspired Spectral Rotations for Extreme Low-Bit Quantization
// (arXiv:2605.25203, manifest id 67, Bucket 2):
// Pairwise spectral (Hadamard/Givens) rotations spread outlier energy
// before extreme low-bit quantization, lowering the peak factor (Sec. 3).
struct SpectralRotationConfig {
    bool enabled = false;  // Default-off
    int bits = 2;
};

std::vector<float> spectral_rotation_quantize(
    const std::vector<float>& w,
    const SpectralRotationConfig& cfg
);


// Smaller Models, Unexpected Costs: Trade-offs in LLM Quantization
// (arXiv:2606.27205, manifest id 68, Bucket 2):
// Multi-objective trade-off selection over normalized error/latency/energy
// candidate configurations (Sec. 4).
struct QuantTradeoffConfig {
    bool enabled = false;  // Default-off
    float w_error = 1.0f;
    float w_latency = 1.0f;
    float w_energy = 1.0f;
};

int quant_tradeoff_select(
    const std::vector<float>& errors,
    const std::vector<float>& latencies_s,
    const std::vector<float>& energies_j,
    const QuantTradeoffConfig& cfg
);

} // namespace nexus
