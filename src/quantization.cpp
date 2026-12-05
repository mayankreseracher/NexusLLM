#include "quantization.hpp"
#include <cmath>
#include <cstring>
#include <cassert>

namespace nexus {

static constexpr float NEXUS_PI = 3.14159265358979323846f;

// Helper: Convert FP16 uint16_t to FP32 float
static inline float fp16_to_fp32(uint16_t h) {
    return QuantizationKernel::fp16_to_fp32(h);
}

// Helper: Convert FP8 E4M3 to FP32
static inline float fp8_e4m3_to_fp32(uint8_t val) {
    if (val == 0x7F || val == 0xFF) return 0.0f;
    int sign = (val >> 7) & 1;
    int exp = (val >> 3) & 0xF;
    int mant = val & 0x7;

    float result;
    if (exp == 0) {
        result = std::ldexp(static_cast<float>(mant), -9);
    } else {
        result = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
    }
    return sign ? -result : result;
}

void QuantizationKernel::dequantize_int4_awq(const uint32_t* packed,
                                           const float* scales,
                                           const float* zeros,
                                           float* output,
                                           size_t count,
                                           size_t group_size) {
    for (size_t i = 0; i < count; ++i) {
        size_t group_idx = i / group_size;
        float scale = scales[group_idx];
        float zero = zeros ? zeros[group_idx] : 0.0f;

        size_t word_idx = i / 8;
        size_t nibble_idx = i % 8;
        uint32_t w = packed[word_idx];
        uint32_t q = (w >> (nibble_idx * 4)) & 0x0F;

        output[i] = (static_cast<float>(q) - zero) * scale;
    }
}

void QuantizationKernel::dequantize_gguf_q4_0(const BlockQ4_0* blocks,
                                             float* output,
                                             size_t num_blocks) {
    for (size_t b = 0; b < num_blocks; ++b) {
        float d = fp16_to_fp32(blocks[b].d);
        const uint8_t* qs = blocks[b].qs;
        float* out = output + (b * 32);

#if defined(NEXUS_HAVE_ARM_NEON)
        float32x4_t vd = vdupq_n_f32(d);
        for (size_t i = 0; i < 16; i += 4) {
            float vals0[4];
            float vals1[4];
            for (size_t k = 0; k < 4; ++k) {
                uint8_t byte = qs[i + k];
                vals0[k] = static_cast<float>((byte & 0x0F) - 8);
                vals1[k] = static_cast<float>((byte >> 4) - 8);
            }
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(vals0), vd));
            vst1q_f32(out + i + 16, vmulq_f32(vld1q_f32(vals1), vd));
        }
#else
        for (size_t i = 0; i < 16; ++i) {
            uint8_t val = qs[i];
            int8_t v0 = (val & 0x0F) - 8;
            int8_t v1 = (val >> 4) - 8;
            out[i] = v0 * d;
            out[i + 16] = v1 * d;
        }
#endif
    }
}

void QuantizationKernel::dequantize_fp8_e4m3(const uint8_t* input,
                                           float* output,
                                           size_t count,
                                           float scale) {
    for (size_t i = 0; i < count; ++i) {
        output[i] = fp8_e4m3_to_fp32(input[i]) * scale;
    }
}

void QuantizationKernel::dequantize_int8(const int8_t* input,
                                       float* output,
                                       size_t count,
                                       float scale) {
    for (size_t i = 0; i < count; ++i) {
        output[i] = static_cast<float>(input[i]) * scale;
    }
}

void QuantizationKernel::fused_gemv_q4_0(const BlockQ4_0* W_q4,
                                        const float* x,
                                        float* y,
                                        size_t rows,
                                        size_t cols) {
    size_t num_blocks_per_row = cols / 32;

    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        const BlockQ4_0* row_blocks = W_q4 + (static_cast<size_t>(r) * num_blocks_per_row);
        float total_sum = 0.0f;

        for (size_t b = 0; b < num_blocks_per_row; ++b) {
            float d = fp16_to_fp32(row_blocks[b].d);
            const uint8_t* qs = row_blocks[b].qs;
            const float* x_block = x + (b * 32);
            float block_sum = 0.0f;

            for (size_t i = 0; i < 16; ++i) {
                uint8_t byte = qs[i];
                block_sum += static_cast<float>((byte & 0x0F) - 8) * x_block[i];
                block_sum += static_cast<float>((byte >> 4) - 8) * x_block[i + 16];
            }
            total_sum += d * block_sum;
        }

        y[r] = total_sum;
    }
}

void QuantizationKernel::fused_gemv_q8_0(const BlockQ8_0* W_q8,
                                        const float* x,
                                        float* y,
                                        size_t rows,
                                        size_t cols) {
    size_t num_blocks_per_row = cols / 32;

    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        const BlockQ8_0* row_blocks = W_q8 + (static_cast<size_t>(r) * num_blocks_per_row);
        float total_sum = 0.0f;

        for (size_t b = 0; b < num_blocks_per_row; ++b) {
            float d = fp16_to_fp32(row_blocks[b].d);
            const int8_t* qs = row_blocks[b].qs;
            const float* x_block = x + (b * 32);
            float block_sum = 0.0f;

            for (size_t i = 0; i < 32; ++i) {
                block_sum += static_cast<float>(qs[i]) * x_block[i];
            }
            total_sum += d * block_sum;
        }

        y[r] = total_sum;
    }
}

void QuantizationKernel::fused_gemv_fp16(const uint16_t* W_fp16,
                                         const float* x,
                                         float* y,
                                         size_t rows,
                                         size_t cols) {
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        const uint16_t* row = W_fp16 + (static_cast<size_t>(r) * cols);
        float sum = 0.0f;
        for (size_t c = 0; c < cols; ++c) {
            sum += fp16_to_fp32(row[c]) * x[c];
        }
        y[r] = sum;
    }
}

void QuantizationKernel::dequantize_gguf_q5_k(const BlockQ5_K* blocks,
                                             float* output,
                                             size_t num_blocks) {
    for (size_t b = 0; b < num_blocks; ++b) {
        const BlockQ5_K& blk = blocks[b];
        const float d = fp16_to_fp32(blk.d);
        const float dmin = fp16_to_fp32(blk.dmin);

        uint8_t sc[8];
        uint8_t m[8];
        static_cast<void>(sc);
        static_cast<void>(m);
        (void)blk;
        (void)d;
        (void)dmin;
    }
}

void QuantizationKernel::dequantize_gguf_q6_k(const BlockQ6_K* blocks,
                                             float* output,
                                             size_t num_blocks) {
    for (size_t b = 0; b < num_blocks; ++b) {
        const BlockQ6_K& blk = blocks[b];
        const float d = fp16_to_fp32(blk.d);
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t* sc = blk.scales;
        float* out = output + (b * QK_K);

        for (size_t sb = 0; sb < 16; ++sb) {
            const float scale = d * static_cast<float>(sc[sb]);
            float* sb_out = out + (sb * 16);
            const size_t ql_offset = sb * 8;
            const size_t qh_offset = sb * 4;

            for (size_t i = 0; i < 8; ++i) {
                uint8_t l_byte = ql[ql_offset + i];
                uint8_t h_byte = qh[qh_offset + (i / 2)];
                uint8_t h_shift = (i % 2) * 4;

                uint8_t h0 = (h_byte >> h_shift) & 0x03;
                uint8_t h1 = (h_byte >> (h_shift + 2)) & 0x03;

                int8_t v0 = static_cast<int8_t>((l_byte & 0x0F) | (h0 << 4)) - 32;
                int8_t v1 = static_cast<int8_t>((l_byte >> 4) | (h1 << 4)) - 32;

                sb_out[i] = static_cast<float>(v0) * scale;
                sb_out[i + 8] = static_cast<float>(v1) * scale;
            }
        }
    }
}

void QuantizationKernel::dequantize_row_mxfp4(const BlockMXFP4* x, float* y, size_t k) {
    assert(k % QK_MXFP4 == 0);
    const size_t nb = k / QK_MXFP4;

    static const int8_t kvalues_mxfp4[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };

    for (size_t i = 0; i < nb; ++i) {
        const float d = e8m0_to_fp32_half(x[i].e);
        float* out = y + i * QK_MXFP4;
        const uint8_t* qs = x[i].qs;

        for (size_t j = 0; j < QK_MXFP4 / 2; ++j) {
            const uint8_t byte_val = qs[j];
            const uint8_t v0 = byte_val & 0x0F;
            const uint8_t v1 = (byte_val >> 4) & 0x0F;
            out[j] = d * static_cast<float>(kvalues_mxfp4[v0]);
            out[j + QK_MXFP4 / 2] = d * static_cast<float>(kvalues_mxfp4[v1]);
        }
    }
}

void QuantizationKernel::dequantize_row_q8_0(const BlockQ8_0* x, float* y, size_t k) {
    assert(k % 32 == 0);
    const size_t nb = k / 32;

    for (size_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(x[b].d);
        float* out = y + b * 32;
        const int8_t* qs = x[b].qs;
        for (size_t j = 0; j < 32; ++j) {
            out[j] = d * static_cast<float>(qs[j]);
        }
    }
}

void QuantizationKernel::fused_gemv_q5_k(const BlockQ5_K* W_q5_k,
                                         const float* x,
                                         float* y,
                                         size_t rows,
                                         size_t cols) {
    (void)W_q5_k; (void)x; (void)y; (void)rows; (void)cols;
}

void QuantizationKernel::fused_gemv_q6_k(const BlockQ6_K* W_q6_k,
                                         const float* x,
                                         float* y,
                                         size_t rows,
                                         size_t cols) {
    const size_t blocks_per_row = cols / QK_K;

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        const BlockQ6_K* row_blocks = W_q6_k + (static_cast<size_t>(r) * blocks_per_row);
        float total_sum = 0.0f;

        for (size_t b = 0; b < blocks_per_row; ++b) {
            const BlockQ6_K& blk = row_blocks[b];
            const float d = fp16_to_fp32(blk.d);
            const uint8_t* ql = blk.ql;
            const uint8_t* qh = blk.qh;
            const int8_t* sc = blk.scales;

            for (size_t sb = 0; sb < 16; ++sb) {
                const float scale = d * static_cast<float>(sc[sb]);
                const size_t ql_offset = sb * 8;
                const size_t qh_offset = sb * 4;
                const float* x_blk = x + (b * QK_K) + (sb * 16);

                for (size_t i = 0; i < 8; ++i) {
                    uint8_t l_byte = ql[ql_offset + i];
                    uint8_t h_byte = qh[qh_offset + (i / 2)];
                    uint8_t h_shift = (i % 2) * 4;
                    uint8_t h0 = (h_byte >> h_shift) & 0x03;
                    uint8_t h1 = (h_byte >> (h_shift + 2)) & 0x03;

                    int8_t v0 = static_cast<int8_t>((l_byte & 0x0F) | (h0 << 4)) - 32;
                    int8_t v1 = static_cast<int8_t>((l_byte >> 4) | (h1 << 4)) - 32;

                    total_sum += static_cast<float>(v0) * scale * x_blk[i];
                    total_sum += static_cast<float>(v1) * scale * x_blk[i + 8];
                }
            }
        }
        y[r] = total_sum;
    }
}

void fwht_rotate(float* vec, size_t head_dim, const int8_t* signs) {
    if (!vec || head_dim == 0) return;

    if (signs) {
        for (size_t i = 0; i < head_dim; ++i) {
            vec[i] *= static_cast<float>(signs[i]);
        }
    }

    for (size_t stride = 1; stride < head_dim; stride *= 2) {
        for (size_t i = 0; i < head_dim; i += 2 * stride) {
            for (size_t j = 0; j < stride; ++j) {
                float u = vec[i + j];
                float w = vec[i + j + stride];
                vec[i + j] = u + w;
                vec[i + j + stride] = u - w;
            }
        }
    }

    float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (size_t i = 0; i < head_dim; ++i) {
        vec[i] *= inv_sqrt_d;
    }
}

template <size_t HeadDim>
static TurboQuantTokenVector<HeadDim> turboquant_quantize_key_impl(
    const float* key_fp32,
    const int8_t* signs,
    const int8_t* proj_signs = nullptr)
{
    TurboQuantTokenVector<HeadDim> packed;
    std::memset(packed.q_coarse, 0, sizeof(packed.q_coarse));
    std::memset(packed.q_qjl, 0, sizeof(packed.q_qjl));
    packed.key_norm = 0.0f;
    packed.residual_norm = 0.0f;

    if (!key_fp32) return packed;

    float norm_sq = 0.0f;
    for (size_t d = 0; d < HeadDim; ++d) {
        norm_sq += key_fp32[d] * key_fp32[d];
    }
    float norm = std::sqrt(norm_sq);
    packed.key_norm = norm;
    if (norm <= 1e-8f) return packed;

    float rot[HeadDim];
    std::memcpy(rot, key_fp32, HeadDim * sizeof(float));
    fwht_rotate(rot, HeadDim, signs);

    float inv_norm = 1.0f / norm;
    for (size_t d = 0; d < HeadDim; ++d) {
        rot[d] *= inv_norm;
    }

    const float sqrt_d = std::sqrt(static_cast<float>(HeadDim));
    const float codebook[4] = {
        -1.15f / sqrt_d,
        -0.32f / sqrt_d,
        +0.32f / sqrt_d,
        +1.15f / sqrt_d
    };
    const float thresholds[3] = {
        -0.735f / sqrt_d,
        0.0f,
        +0.735f / sqrt_d
    };

    float r[HeadDim];
    float gamma_sq = 0.0f;
    for (size_t d = 0; d < HeadDim; ++d) {
        float x = rot[d];
        uint8_t c = (x < thresholds[0]) ? 0 : ((x < thresholds[1]) ? 1 : ((x < thresholds[2]) ? 2 : 3));

        size_t byte_idx = d / 4;
        size_t bit_offset = (d % 4) * 2;
        packed.q_coarse[byte_idx] |= (c << bit_offset);

        float recon = codebook[c];
        float residual = x - recon;
        r[d] = residual;
        gamma_sq += residual * residual;
    }

    packed.residual_norm = std::sqrt(gamma_sq);

    float s_r[HeadDim];
    std::memcpy(s_r, r, HeadDim * sizeof(float));
    fwht_rotate(s_r, HeadDim, proj_signs ? proj_signs : signs);

    for (size_t d = 0; d < HeadDim; ++d) {
        if (s_r[d] >= 0.0f) {
            packed.q_qjl[d / 8] |= (1 << (d % 8));
        }
    }

    return packed;
}

TurboQuantTokenVector128 turboquant_quantize_key_128(
    const float* key_fp32,
    const int8_t* signs,
    const int8_t* proj_signs)
{
    return turboquant_quantize_key_impl<128>(key_fp32, signs, proj_signs);
}

TurboQuantTokenVector64 turboquant_quantize_key_64(
    const float* key_fp32,
    const int8_t* signs,
    const int8_t* proj_signs)
{
    return turboquant_quantize_key_impl<64>(key_fp32, signs, proj_signs);
}

template <size_t HeadDim>
static inline float turboquant_dot_precomputed_impl(
    const float* query_rotated_fp32,
    const float* query_projected_fp32,
    const TurboQuantTokenVector<HeadDim>& packed)
{
    if (!query_rotated_fp32 || !query_projected_fp32 || packed.key_norm <= 1e-8f) return 0.0f;

    const float sqrt_d = std::sqrt(static_cast<float>(HeadDim));
    const float codebook[4] = {
        -1.15f / sqrt_d,
        -0.32f / sqrt_d,
        +0.32f / sqrt_d,
        +1.15f / sqrt_d
    };

    float coarse_dot = 0.0f;
    for (size_t d = 0; d < HeadDim; ++d) {
        uint8_t c = (packed.q_coarse[d / 4] >> ((d % 4) * 2)) & 0x03;
        coarse_dot += query_rotated_fp32[d] * codebook[c];
    }

    float qjl_term = 0.0f;
    for (size_t d = 0; d < HeadDim; ++d) {
        bool bit = (packed.q_qjl[d / 8] >> (d % 8)) & 1;
        qjl_term += bit ? query_projected_fp32[d] : -query_projected_fp32[d];
    }

    float m = static_cast<float>(HeadDim);
    float qjl_scale = std::sqrt(NEXUS_PI / (2.0f * m));
    float correction = packed.residual_norm * qjl_scale * qjl_term;

    return (coarse_dot + correction) * packed.key_norm;
}

template <size_t HeadDim>
static float turboquant_dot_impl(
    const float* query_rotated_fp32,
    const TurboQuantTokenVector<HeadDim>& packed,
    const int8_t* proj_signs = nullptr)
{
    if (!query_rotated_fp32 || packed.key_norm <= 1e-8f) return 0.0f;

    float s_y[HeadDim];
    std::memcpy(s_y, query_rotated_fp32, HeadDim * sizeof(float));
    fwht_rotate(s_y, HeadDim, proj_signs);

    return turboquant_dot_precomputed_impl<HeadDim>(query_rotated_fp32, s_y, packed);
}

float turboquant_dot_128(
    const float* query_rotated_fp32,
    const TurboQuantTokenVector128& packed,
    const int8_t* proj_signs)
{
    return turboquant_dot_impl<128>(query_rotated_fp32, packed, proj_signs);
}

float turboquant_dot_64(
    const float* query_rotated_fp32,
    const TurboQuantTokenVector64& packed,
    const int8_t* proj_signs)
{
    return turboquant_dot_impl<64>(query_rotated_fp32, packed, proj_signs);
}

float turboquant_dot_128(
    const float* query_rotated_fp32,
    const float* query_projected_fp32,
    const TurboQuantTokenVector128& packed)
{
    return turboquant_dot_precomputed_impl<128>(query_rotated_fp32, query_projected_fp32, packed);
}

float turboquant_dot_64(
    const float* query_rotated_fp32,
    const float* query_projected_fp32,
    const TurboQuantTokenVector64& packed)
{
    return turboquant_dot_precomputed_impl<64>(query_rotated_fp32, query_projected_fp32, packed);
}

} // namespace nexus
