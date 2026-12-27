#include "quantization.hpp"
#include <cmath>
#include <cstring>
#include <cassert>

namespace nexus {

// Helper: Convert FP16 uint16_t to FP32 float
static inline float fp16_to_fp32(uint16_t h) {
    return QuantizationKernel::fp16_to_fp32(h);
}

// Helper: Convert FP8 E4M3 to FP32
static inline float fp8_e4m3_to_fp32(uint8_t val) {
    if (val == 0x7F || val == 0xFF) return 0.0f; // NaN
    int sign = (val >> 7) & 1;
    int exp = (val >> 3) & 0xF;
    int mant = val & 0x7;

    float result;
    if (exp == 0) {
        result = std::ldexp(static_cast<float>(mant), -9); // subnormal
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
        // ARM NEON vector path for Apple Silicon M1-M4 & aarch64 Linux
        float32x4_t vd = vdupq_n_f32(d);
        for (size_t i = 0; i < 16; i += 4) {
            float vals0[4];
            float vals1[4];
            for (size_t k = 0; k < 4; ++k) {
                uint8_t byte = qs[i + k];
                vals0[k] = static_cast<float>((byte & 0x0F) - 8);
                vals1[k] = static_cast<float>((byte >> 4) - 8);
            }
            float32x4_t v0 = vmulq_f32(vld1q_f32(vals0), vd);
            float32x4_t v1 = vmulq_f32(vld1q_f32(vals1), vd);
            vst1q_f32(out + i, v0);
            vst1q_f32(out + i + 16, v1);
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

void QuantizationKernel::fused_gemv_int4(const uint32_t* W_packed, 
                                       const float* x, 
                                       const float* scales, 
                                       const float* zeros, 
                                       float* y, 
                                       size_t rows, 
                                       size_t cols, 
                                       size_t group_size) {
    // Packed row stride must cover a partial final word (cols need not be a
    // multiple of 8), and group stride must round up (cols need not be a
    // multiple of group_size). Floor division here misaligns rows > 0.
    const size_t packed_cols = (cols + 7) / 8;
    const size_t groups_per_row = (group_size != 0) ? ((cols + group_size - 1) / group_size) : 0;
    for (size_t r = 0; r < rows; ++r) {
        const uint32_t* row_packed = W_packed + (r * packed_cols);
        size_t g_base = r * groups_per_row;

#if defined(NEXUS_HAVE_ARM_NEON)
        // High-throughput ARM NEON vector accumulator
        float32x4_t v_acc = vdupq_n_f32(0.0f);
        size_t c = 0;
        for (; c + 4 <= cols; c += 4) {
            // A vector chunk must lie within a single quantization group;
            // otherwise fall back to per-element scale/zero lookup.
            if ((c % group_size) + 4 > group_size) {
                for (size_t k = 0; k < 4; ++k) {
                    size_t col_idx = c + k;
                    size_t g_idx = g_base + (col_idx / group_size);
                    float scale = scales[g_idx];
                    float zero = zeros ? zeros[g_idx] : 0.0f;
                    uint32_t word = row_packed[col_idx / 8];
                    uint32_t q = (word >> ((col_idx % 8) * 4)) & 0x0F;
                    float w = (static_cast<float>(q) - zero) * scale;
                    v_acc = vfmaq_f32(v_acc, vdupq_n_f32(w * x[col_idx]), vdupq_n_f32(0.0f));
                }
                continue;
            }
            size_t g_idx = g_base + (c / group_size);
            float scale = scales[g_idx];
            float zero = zeros ? zeros[g_idx] : 0.0f;

            float w_deq[4];
            for (size_t k = 0; k < 4; ++k) {
                size_t col_idx = c + k;
                uint32_t word = row_packed[col_idx / 8];
                uint32_t q = (word >> ((col_idx % 8) * 4)) & 0x0F;
                w_deq[k] = (static_cast<float>(q) - zero) * scale;
            }
            float32x4_t vw = vld1q_f32(w_deq);
            float32x4_t vx = vld1q_f32(x + c);
            v_acc = vfmaq_f32(v_acc, vw, vx);
        }
        float sum = vaddvq_f32(v_acc);
        for (; c < cols; ++c) {
            size_t g_idx = g_base + (c / group_size);
            float scale = scales[g_idx];
            float zero = zeros ? zeros[g_idx] : 0.0f;
            uint32_t word = row_packed[c / 8];
            uint32_t q = (word >> ((c % 8) * 4)) & 0x0F;
            float w = (static_cast<float>(q) - zero) * scale;
            sum += w * x[c];
        }
        y[r] = sum;

#elif defined(NEXUS_HAVE_AVX2)
        // High-throughput AVX2 + FMA vector accumulator
        __m256 v_acc = _mm256_setzero_ps();
        float chunk_scalar = 0.0f; // accumulated by group-straddling chunks (below)
        size_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            // A vector chunk must lie within a single quantization group;
            // otherwise fall back to per-element scale/zero lookup.
            if ((c % group_size) + 8 > group_size) {
                for (size_t k = 0; k < 8; ++k) {
                    size_t col_idx = c + k;
                    size_t g_idx = g_base + (col_idx / group_size);
                    float scale = scales[g_idx];
                    float zero = zeros ? zeros[g_idx] : 0.0f;
                    uint32_t word = row_packed[col_idx / 8];
                    uint32_t q = (word >> ((col_idx % 8) * 4)) & 0x0F;
                    float w = (static_cast<float>(q) - zero) * scale;
                    chunk_scalar += w * x[col_idx];
                }
                continue;
            }
            size_t g_idx = g_base + (c / group_size);
            float scale = scales[g_idx];
            float zero = zeros ? zeros[g_idx] : 0.0f;

            alignas(32) float w_deq[8];
            uint32_t word = row_packed[c / 8];
            for (size_t k = 0; k < 8; ++k) {
                uint32_t q = (word >> (k * 4)) & 0x0F;
                w_deq[k] = (static_cast<float>(q) - zero) * scale;
            }
            __m256 vw = _mm256_load_ps(w_deq);
            __m256 vx = _mm256_loadu_ps(x + c);
            v_acc = _mm256_fmadd_ps(vw, vx, v_acc);
        }

        // Horizontal reduction of 8 floats in __m256
        alignas(32) float acc_arr[8];
        _mm256_store_ps(acc_arr, v_acc);
        float sum = acc_arr[0] + acc_arr[1] + acc_arr[2] + acc_arr[3] +
                    acc_arr[4] + acc_arr[5] + acc_arr[6] + acc_arr[7] + chunk_scalar;

        for (; c < cols; ++c) {
            size_t g_idx = g_base + (c / group_size);
            float scale = scales[g_idx];
            float zero = zeros ? zeros[g_idx] : 0.0f;
            uint32_t word = row_packed[c / 8];
            uint32_t q = (word >> ((c % 8) * 4)) & 0x0F;
            float w = (static_cast<float>(q) - zero) * scale;
            sum += w * x[c];
        }
        y[r] = sum;

#else
        // Portable scalar fallback
        float sum = 0.0f;
        for (size_t c = 0; c < cols; ++c) {
            size_t g_idx = g_base + (c / group_size);
            float scale = scales[g_idx];
            float zero = zeros ? zeros[g_idx] : 0.0f;

            uint32_t word = row_packed[c / 8];
            uint32_t q = (word >> ((c % 8) * 4)) & 0x0F;
            float w = (static_cast<float>(q) - zero) * scale;
            sum += w * x[c];
        }
        y[r] = sum;
#endif
    }
}

void QuantizationKernel::fused_gemv_fp8(const uint8_t* W_fp8, 
                                      const float* x, 
                                      float* y, 
                                      size_t rows, 
                                      size_t cols, 
                                      float weight_scale) {
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* row_weights = W_fp8 + (r * cols);

#if defined(NEXUS_HAVE_ARM_NEON)
        float32x4_t v_acc = vdupq_n_f32(0.0f);
        size_t c = 0;
        for (; c + 4 <= cols; c += 4) {
            float w_deq[4];
            for (size_t k = 0; k < 4; ++k) {
                w_deq[k] = fp8_e4m3_to_fp32(row_weights[c + k]) * weight_scale;
            }
            float32x4_t vw = vld1q_f32(w_deq);
            float32x4_t vx = vld1q_f32(x + c);
            v_acc = vfmaq_f32(v_acc, vw, vx);
        }
        float sum = vaddvq_f32(v_acc);
        for (; c < cols; ++c) {
            float w = fp8_e4m3_to_fp32(row_weights[c]) * weight_scale;
            sum += w * x[c];
        }
        y[r] = sum;

#elif defined(NEXUS_HAVE_AVX2)
        __m256 v_acc = _mm256_setzero_ps();
        size_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            alignas(32) float w_deq[8];
            for (size_t k = 0; k < 8; ++k) {
                w_deq[k] = fp8_e4m3_to_fp32(row_weights[c + k]) * weight_scale;
            }
            __m256 vw = _mm256_load_ps(w_deq);
            __m256 vx = _mm256_loadu_ps(x + c);
            v_acc = _mm256_fmadd_ps(vw, vx, v_acc);
        }
        alignas(32) float acc_arr[8];
        _mm256_store_ps(acc_arr, v_acc);
        float sum = acc_arr[0] + acc_arr[1] + acc_arr[2] + acc_arr[3] +
                    acc_arr[4] + acc_arr[5] + acc_arr[6] + acc_arr[7];

        for (; c < cols; ++c) {
            float w = fp8_e4m3_to_fp32(row_weights[c]) * weight_scale;
            sum += w * x[c];
        }
        y[r] = sum;

#else
        float sum = 0.0f;
        for (size_t c = 0; c < cols; ++c) {
            float w = fp8_e4m3_to_fp32(row_weights[c]) * weight_scale;
            sum += w * x[c];
        }
        y[r] = sum;
#endif
    }
}

void QuantizationKernel::fused_gemv_q4_0(const BlockQ4_0* W_q4,
                                        const float* x,
                                        float* y,
                                        size_t rows,
                                        size_t cols) {
    size_t num_blocks_per_row = cols / 32;

    for (size_t r = 0; r < rows; ++r) {
        const BlockQ4_0* row_blocks = W_q4 + (r * num_blocks_per_row);
        float total_sum = 0.0f;

        for (size_t b = 0; b < num_blocks_per_row; ++b) {
            float d = fp16_to_fp32(row_blocks[b].d);
            const uint8_t* qs = row_blocks[b].qs;
            const float* x_block = x + (b * 32);
            float block_sum = 0.0f;

#if defined(NEXUS_HAVE_AVX2)
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();

            alignas(32) float w_low[16];
            alignas(32) float w_high[16];
            for (size_t i = 0; i < 16; ++i) {
                uint8_t byte = qs[i];
                w_low[i] = static_cast<float>((byte & 0x0F) - 8);
                w_high[i] = static_cast<float>((byte >> 4) - 8);
            }

            acc0 = _mm256_fmadd_ps(_mm256_load_ps(w_low), _mm256_loadu_ps(x_block), acc0);
            acc0 = _mm256_fmadd_ps(_mm256_load_ps(w_low + 8), _mm256_loadu_ps(x_block + 8), acc0);

            acc1 = _mm256_fmadd_ps(_mm256_load_ps(w_high), _mm256_loadu_ps(x_block + 16), acc1);
            acc1 = _mm256_fmadd_ps(_mm256_load_ps(w_high + 8), _mm256_loadu_ps(x_block + 24), acc1);

            __m256 acc = _mm256_add_ps(acc0, acc1);
            alignas(32) float arr[8];
            _mm256_store_ps(arr, acc);
            block_sum = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];

#elif defined(NEXUS_HAVE_ARM_NEON)
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            for (size_t i = 0; i < 16; i += 4) {
                float w0[4], w1[4];
                for (size_t k = 0; k < 4; ++k) {
                    uint8_t byte = qs[i + k];
                    w0[k] = static_cast<float>((byte & 0x0F) - 8);
                    w1[k] = static_cast<float>((byte >> 4) - 8);
                }
                acc0 = vfmaq_f32(acc0, vld1q_f32(w0), vld1q_f32(x_block + i));
                acc1 = vfmaq_f32(acc1, vld1q_f32(w1), vld1q_f32(x_block + 16 + i));
            }
            block_sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
            for (size_t i = 0; i < 16; ++i) {
                uint8_t byte = qs[i];
                block_sum += static_cast<float>((byte & 0x0F) - 8) * x_block[i];
                block_sum += static_cast<float>((byte >> 4) - 8) * x_block[i + 16];
            }
#endif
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

    for (size_t r = 0; r < rows; ++r) {
        const BlockQ8_0* row_blocks = W_q8 + (r * num_blocks_per_row);
        float total_sum = 0.0f;

        for (size_t b = 0; b < num_blocks_per_row; ++b) {
            float d = fp16_to_fp32(row_blocks[b].d);
            const int8_t* qs = row_blocks[b].qs;
            const float* x_block = x + (b * 32);
            float block_sum = 0.0f;

#if defined(NEXUS_HAVE_AVX2)
            __m256 acc = _mm256_setzero_ps();
            for (size_t i = 0; i < 32; i += 8) {
                alignas(32) float w_f[8];
                for (size_t k = 0; k < 8; ++k) {
                    w_f[k] = static_cast<float>(qs[i + k]);
                }
                acc = _mm256_fmadd_ps(_mm256_load_ps(w_f), _mm256_loadu_ps(x_block + i), acc);
            }
            alignas(32) float arr[8];
            _mm256_store_ps(arr, acc);
            block_sum = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
#elif defined(NEXUS_HAVE_ARM_NEON)
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t i = 0; i < 32; i += 4) {
                float w_f[4];
                for (size_t k = 0; k < 4; ++k) w_f[k] = static_cast<float>(qs[i + k]);
                acc = vfmaq_f32(acc, vld1q_f32(w_f), vld1q_f32(x_block + i));
            }
            block_sum = vaddvq_f32(acc);
#else
            for (size_t i = 0; i < 32; ++i) {
                block_sum += static_cast<float>(qs[i]) * x_block[i];
            }
#endif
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
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t* row = W_fp16 + (r * cols);
        float sum = 0.0f;
        size_t c = 0;

#if defined(NEXUS_HAVE_AVX2)
        __m256 v_acc = _mm256_setzero_ps();
        for (; c + 8 <= cols; c += 8) {
            alignas(32) float w_f[8];
            for (size_t k = 0; k < 8; ++k) {
                w_f[k] = fp16_to_fp32(row[c + k]);
            }
            v_acc = _mm256_fmadd_ps(_mm256_load_ps(w_f), _mm256_loadu_ps(x + c), v_acc);
        }
        alignas(32) float arr[8];
        _mm256_store_ps(arr, v_acc);
        sum = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
#endif

        for (; c < cols; ++c) {
            sum += fp16_to_fp32(row[c]) * x[c];
        }
        y[r] = sum;
    }
}

void QuantizationKernel::fused_gemv_bf16(const uint16_t* W_bf16,
                                         const float* x,
                                         float* y,
                                         size_t rows,
                                         size_t cols) {
    if (!W_bf16 || !x || !y) return;
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t* row = W_bf16 + (r * cols);
        float sum = 0.0f;
        size_t c = 0;

#if defined(NEXUS_HAVE_AVX2)
        __m256 v_acc = _mm256_setzero_ps();
        for (; c + 8 <= cols; c += 8) {
            __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + c));
            __m256i v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
            __m256 vw = _mm256_castsi256_ps(v32);
            __m256 vx = _mm256_loadu_ps(x + c);
            v_acc = _mm256_fmadd_ps(vw, vx, v_acc);
        }
        alignas(32) float arr[8];
        _mm256_store_ps(arr, v_acc);
        sum = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
#endif

        for (; c < cols; ++c) {
            sum += bf16_to_fp32(row[c]) * x[c];
        }
        y[r] = sum;
    }
}

// -----------------------------------------------------------------------------
// GGUF Q5_K & Q6_K Dequantization and Fused GEMV Implementation
// Follows standard GGML k-quants specification (256 elements per super-block)
// -----------------------------------------------------------------------------

// Helper to unpack 16 6-bit scales and 16 6-bit mins from 12 bytes
static inline void unpack_q5_k_scales(const uint8_t* s, uint8_t* sc, uint8_t* m) {
    // 12 bytes hold 24 4-bit nibbles or packed 6-bit pairs
    // In GGUF Q5_K:
    // s[0..3] low 6 bits for scales 0..3, high 2 bits are low 2 bits of min 0..3
    // s[4..7] low 6 bits for scales 4..7, high 2 bits are high 4 bits of min 0..3
    // etc.
    for (int i = 0; i < 4; ++i) {
        sc[i]     = s[i] & 0x3F;
        m[i]      = s[i+4] & 0x3F;
        sc[i+4]   = (s[i+8] & 0x0F) | ((s[i] >> 6) << 4);
        m[i+4]    = (s[i+8] >> 4)   | ((s[i+4] >> 6) << 4);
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
        unpack_q5_k_scales(blk.scales, sc, m);

        const uint8_t* qh = blk.qh;
        const uint8_t* qs = blk.qs;
        float* out = output + (b * QK_K);

        // 8 sub-blocks of 32 values = 256 values
        for (size_t sb = 0; sb < 8; ++sb) {
            const float scale = d * sc[sb];
            const float min_val = dmin * m[sb];
            const size_t qh_offset = sb * 4;
            const size_t qs_offset = sb * 16;
            float* sb_out = out + (sb * 32);

            for (size_t i = 0; i < 16; ++i) {
                uint8_t q_byte = qs[qs_offset + i];
                uint8_t h_byte = qh[qh_offset + (i / 4)];
                uint8_t h_shift_l = (i % 4) * 2;
                uint8_t h_shift_h = h_shift_l + 1;

                uint8_t h0 = (h_byte >> h_shift_l) & 1;
                uint8_t h1 = (h_byte >> h_shift_h) & 1;

                uint8_t v0 = (q_byte & 0x0F) | (h0 << 4);
                uint8_t v1 = (q_byte >> 4)   | (h1 << 4);

                sb_out[i]      = static_cast<float>(v0) * scale - min_val;
                sb_out[i + 16] = static_cast<float>(v1) * scale - min_val;
            }
        }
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

        // 16 sub-blocks of 16 values = 256 values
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
                int8_t v1 = static_cast<int8_t>((l_byte >> 4)   | (h1 << 4)) - 32;

                sb_out[i]     = static_cast<float>(v0) * scale;
                sb_out[i + 8] = static_cast<float>(v1) * scale;
            }
        }
    }
}

void QuantizationKernel::dequantize_row_mxfp4(const BlockMXFP4* x, float* y, size_t k) {
    assert(k % QK_MXFP4 == 0);
    const size_t nb = k / QK_MXFP4;

    // E2M1 lookup table (2x-scaled integers; paired with e8m0_to_fp32_half() which divides scale by 2,
    // yielding exact OCP MXFP4 E2M1 magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6)
    // Ref: OCP Microscaling Formats (MX) Specification v1.0 & GGML kvalues_mxfp4
    static const int8_t kvalues_mxfp4[16] = {
        0,  1,  2,  3,  4,  6,  8,  12,   // Positive (0-7)
        0, -1, -2, -3, -4, -6, -8, -12    // Negative (8-15)
    };

    for (size_t i = 0; i < nb; ++i) {
        const float d = e8m0_to_fp32_half(x[i].e);
        float* out = y + i * QK_MXFP4;
        const uint8_t* qs = x[i].qs;

        for (size_t j = 0; j < QK_MXFP4 / 2; ++j) {
            const uint8_t byte_val = qs[j];
            const uint8_t v0 = byte_val & 0x0F;
            const uint8_t v1 = (byte_val >> 4) & 0x0F;

            out[j]                  = d * static_cast<float>(kvalues_mxfp4[v0]);
            out[j + QK_MXFP4 / 2]   = d * static_cast<float>(kvalues_mxfp4[v1]);
        }
    }
}

void QuantizationKernel::fused_gemv_mxfp4(const BlockMXFP4* W_mxfp4,
                                          const float* x,
                                          float* y,
                                          size_t rows,
                                          size_t cols) {
    if (!W_mxfp4 || !x || !y || cols % QK_MXFP4 != 0) return;
    const size_t nb = cols / QK_MXFP4;
    static const int8_t kvalues_mxfp4[16] = {
        0,  1,  2,  3,  4,  6,  8,  12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
#if defined(NEXUS_HAVE_AVX2)
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
#endif
    for (size_t r = 0; r < rows; ++r) {
        const BlockMXFP4* row = W_mxfp4 + (r * nb);
#if defined(NEXUS_HAVE_AVX2)
        __m256 acc = _mm256_setzero_ps();
        for (size_t b = 0; b < nb; ++b) {
            const __m256 vsc = _mm256_set1_ps(e8m0_to_fp32_half(row[b].e));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            const __m128i lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask0f));
            const __m128i hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
            const size_t off = b * QK_MXFP4;
            __m256 d = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8)), _mm256_loadu_ps(x + off));
            d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8))), _mm256_loadu_ps(x + off + 8), d);
            d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8)), _mm256_loadu_ps(x + off + 16), d);
            d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8))), _mm256_loadu_ps(x + off + 24), d);
            acc = _mm256_fmadd_ps(vsc, d, acc);
        }
        alignas(32) float arr[8];
        _mm256_store_ps(arr, acc);
        y[r] = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
#else
        float total = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const float d = e8m0_to_fp32_half(row[b].e);
            const uint8_t* qs = row[b].qs;
            const float* xp = x + b * QK_MXFP4;
            float bsum = 0.0f;
            for (size_t j = 0; j < QK_MXFP4 / 2; ++j) {
                const uint8_t bv = qs[j];
                bsum += static_cast<float>(kvalues_mxfp4[bv & 0x0F]) * xp[j]
                      + static_cast<float>(kvalues_mxfp4[(bv >> 4) & 0x0F]) * xp[j + QK_MXFP4 / 2];
            }
            total += d * bsum;
        }
        y[r] = total;
#endif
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
    const size_t blocks_per_row = cols / QK_K;

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (size_t r = 0; r < rows; ++r) {
        const BlockQ5_K* row_blocks = W_q5_k + (r * blocks_per_row);
        float total_sum = 0.0f;

        for (size_t b = 0; b < blocks_per_row; ++b) {
            const BlockQ5_K& blk = row_blocks[b];
            const float d = fp16_to_fp32(blk.d);
            const float dmin = fp16_to_fp32(blk.dmin);

            uint8_t sc[8];
            uint8_t m[8];
            unpack_q5_k_scales(blk.scales, sc, m);

            const uint8_t* qh = blk.qh;
            const uint8_t* qs = blk.qs;
            const float* x_blk = x + (b * QK_K);

            for (size_t sb = 0; sb < 8; ++sb) {
                const float scale = d * sc[sb];
                const float min_val = dmin * m[sb];
                const size_t qh_offset = sb * 4;
                const size_t qs_offset = sb * 16;
                const float* x_sb = x_blk + (sb * 32);

#if defined(NEXUS_HAVE_AVX2)
                __m256 v_acc = _mm256_setzero_ps();
                __m256 v_scale = _mm256_set1_ps(scale);
                __m256 v_min = _mm256_set1_ps(min_val);

                alignas(32) float w_sb[32];
                for (size_t i = 0; i < 16; ++i) {
                    uint8_t q_byte = qs[qs_offset + i];
                    uint8_t h_byte = qh[qh_offset + (i / 4)];
                    uint8_t h_shift_l = (i % 4) * 2;
                    uint8_t h_shift_h = h_shift_l + 1;

                    uint8_t h0 = (h_byte >> h_shift_l) & 1;
                    uint8_t h1 = (h_byte >> h_shift_h) & 1;

                    w_sb[i]      = static_cast<float>((q_byte & 0x0F) | (h0 << 4));
                    w_sb[i + 16] = static_cast<float>((q_byte >> 4)   | (h1 << 4));
                }

                for (size_t vi = 0; vi < 32; vi += 8) {
                    __m256 vw = _mm256_fmsub_ps(_mm256_load_ps(w_sb + vi), v_scale, v_min);
                    __m256 vx = _mm256_loadu_ps(x_sb + vi);
                    v_acc = _mm256_fmadd_ps(vw, vx, v_acc);
                }

                alignas(32) float arr[8];
                _mm256_store_ps(arr, v_acc);
                total_sum += arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
#elif defined(NEXUS_HAVE_ARM_NEON)
                float32x4_t v_acc = vdupq_n_f32(0.0f);
                float32x4_t v_scale = vdupq_n_f32(scale);
                float32x4_t v_min = vdupq_n_f32(min_val);

                float w_sb[32];
                for (size_t i = 0; i < 16; ++i) {
                    uint8_t q_byte = qs[qs_offset + i];
                    uint8_t h_byte = qh[qh_offset + (i / 4)];
                    uint8_t h_shift_l = (i % 4) * 2;
                    uint8_t h_shift_h = h_shift_l + 1;

                    uint8_t h0 = (h_byte >> h_shift_l) & 1;
                    uint8_t h1 = (h_byte >> h_shift_h) & 1;

                    w_sb[i]      = static_cast<float>((q_byte & 0x0F) | (h0 << 4));
                    w_sb[i + 16] = static_cast<float>((q_byte >> 4)   | (h1 << 4));
                }

                for (size_t vi = 0; vi < 32; vi += 4) {
                    float32x4_t vw = vsubq_f32(vmulq_f32(vld1q_f32(w_sb + vi), v_scale), v_min);
                    float32x4_t vx = vld1q_f32(x_sb + vi);
                    v_acc = vfmaq_f32(v_acc, vw, vx);
                }
                total_sum += vaddvq_f32(v_acc);
#else
                for (size_t i = 0; i < 16; ++i) {
                    uint8_t q_byte = qs[qs_offset + i];
                    uint8_t h_byte = qh[qh_offset + (i / 4)];
                    uint8_t h_shift_l = (i % 4) * 2;
                    uint8_t h_shift_h = h_shift_l + 1;

                    uint8_t h0 = (h_byte >> h_shift_l) & 1;
                    uint8_t h1 = (h_byte >> h_shift_h) & 1;

                    float w0 = static_cast<float>((q_byte & 0x0F) | (h0 << 4)) * scale - min_val;
                    float w1 = static_cast<float>((q_byte >> 4)   | (h1 << 4)) * scale - min_val;

                    total_sum += w0 * x_sb[i];
                    total_sum += w1 * x_sb[i + 16];
                }
#endif
            }
        }
        y[r] = total_sum;
    }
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
    for (size_t r = 0; r < rows; ++r) {
        const BlockQ6_K* row_blocks = W_q6_k + (r * blocks_per_row);
        float total_sum = 0.0f;

        for (size_t b = 0; b < blocks_per_row; ++b) {
            const BlockQ6_K& blk = row_blocks[b];
            const float d = fp16_to_fp32(blk.d);
            const uint8_t* ql = blk.ql;
            const uint8_t* qh = blk.qh;
            const int8_t* sc = blk.scales;
            const float* x_blk = x + (b * QK_K);

            for (size_t sb = 0; sb < 16; ++sb) {
                const float scale = d * static_cast<float>(sc[sb]);
                const size_t ql_offset = sb * 8;
                const size_t qh_offset = sb * 4;
                const float* x_sb = x_blk + (sb * 16);

#if defined(NEXUS_HAVE_AVX2)
                alignas(32) float w_sb[16];
                for (size_t i = 0; i < 8; ++i) {
                    uint8_t l_byte = ql[ql_offset + i];
                    uint8_t h_byte = qh[qh_offset + (i / 2)];
                    uint8_t h_shift = (i % 2) * 4;

                    uint8_t h0 = (h_byte >> h_shift) & 0x03;
                    uint8_t h1 = (h_byte >> (h_shift + 2)) & 0x03;

                    int8_t v0 = static_cast<int8_t>((l_byte & 0x0F) | (h0 << 4)) - 32;
                    int8_t v1 = static_cast<int8_t>((l_byte >> 4)   | (h1 << 4)) - 32;

                    w_sb[i]     = static_cast<float>(v0);
                    w_sb[i + 8] = static_cast<float>(v1);
                }

                __m256 v_scale = _mm256_set1_ps(scale);
                __m256 vw0 = _mm256_mul_ps(_mm256_load_ps(w_sb), v_scale);
                __m256 vw1 = _mm256_mul_ps(_mm256_load_ps(w_sb + 8), v_scale);

                __m256 v_acc = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(x_sb), _mm256_setzero_ps());
                v_acc = _mm256_fmadd_ps(vw1, _mm256_loadu_ps(x_sb + 8), v_acc);

                alignas(32) float arr[8];
                _mm256_store_ps(arr, v_acc);
                total_sum += arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
#elif defined(NEXUS_HAVE_ARM_NEON)
                float32x4_t v_scale = vdupq_n_f32(scale);
                float32x4_t v_acc = vdupq_n_f32(0.0f);

                // Fill weights in scalar element order (lows at [0..8), highs at
                // [8..16)) so each NEON lane pairs with its contiguous x element.
                // (The previous interleaved fill paired hi elements with x[i+1..].)
                float w_sb[16];
                for (size_t i = 0; i < 8; ++i) {
                    uint8_t l_byte = ql[ql_offset + i];
                    uint8_t h_byte = qh[qh_offset + (i / 2)];
                    uint8_t h_shift = (i % 2) * 4;

                    uint8_t h0 = (h_byte >> h_shift) & 0x03;
                    uint8_t h1 = (h_byte >> (h_shift + 2)) & 0x03;

                    int8_t v0 = static_cast<int8_t>((l_byte & 0x0F) | (h0 << 4)) - 32;
                    int8_t v1 = static_cast<int8_t>((l_byte >> 4)   | (h1 << 4)) - 32;

                    w_sb[i]     = static_cast<float>(v0);
                    w_sb[i + 8] = static_cast<float>(v1);
                }

                for (size_t vi = 0; vi < 16; vi += 4) {
                    float32x4_t vw = vmulq_f32(vld1q_f32(w_sb + vi), v_scale);
                    float32x4_t vx = vld1q_f32(x_sb + vi);
                    v_acc = vfmaq_f32(v_acc, vw, vx);
                }
                total_sum += vaddvq_f32(v_acc);
#else
                for (size_t i = 0; i < 8; ++i) {
                    uint8_t l_byte = ql[ql_offset + i];
                    uint8_t h_byte = qh[qh_offset + (i / 2)];
                    uint8_t h_shift = (i % 2) * 4;

                    uint8_t h0 = (h_byte >> h_shift) & 0x03;
                    uint8_t h1 = (h_byte >> (h_shift + 2)) & 0x03;

                    int8_t v0 = static_cast<int8_t>((l_byte & 0x0F) | (h0 << 4)) - 32;
                    int8_t v1 = static_cast<int8_t>((l_byte >> 4)   | (h1 << 4)) - 32;

                    total_sum += (static_cast<float>(v0) * scale) * x_sb[i];
                    total_sum += (static_cast<float>(v1) * scale) * x_sb[i + 8];
                }
#endif
            }
        }
        y[r] = total_sum;
    }
}

// ============================================================================
// TurboQuant (arXiv:2504.19874) Fast Walsh-Hadamard Transform & Quantization
// ============================================================================

void fwht_rotate(float* vec, size_t head_dim, const int8_t* signs) {
    if (!vec || head_dim == 0) return;

    // 1. Diagonal randomized sign flips: D * x
    if (signs) {
        for (size_t i = 0; i < head_dim; ++i) {
            vec[i] *= static_cast<float>(signs[i]);
        }
    }

    // 2. Walsh-Hadamard butterfly stages: H * (D * x)
    for (size_t stride = 1; stride < head_dim; stride *= 2) {
        for (size_t i = 0; i < head_dim; i += 2 * stride) {
            size_t j = 0;
#if defined(NEXUS_HAVE_AVX2) || defined(__AVX2__)
            for (; j + 8 <= stride; j += 8) {
                __m256 u = _mm256_loadu_ps(vec + i + j);
                __m256 w = _mm256_loadu_ps(vec + i + j + stride);
                __m256 sum = _mm256_add_ps(u, w);
                __m256 diff = _mm256_sub_ps(u, w);
                _mm256_storeu_ps(vec + i + j, sum);
                _mm256_storeu_ps(vec + i + j + stride, diff);
            }
#endif
            for (; j < stride; ++j) {
                float u = vec[i + j];
                float w = vec[i + j + stride];
                vec[i + j] = u + w;
                vec[i + j + stride] = u - w;
            }
        }
    }

    // 3. Orthonormal scaling: 1 / sqrt(d) (ensures Parseval energy preservation and R^T R = I)
    float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    size_t i = 0;
#if defined(NEXUS_HAVE_AVX2) || defined(__AVX2__)
    __m256 v_scale = _mm256_set1_ps(inv_sqrt_d);
    for (; i + 8 <= head_dim; i += 8) {
        __m256 v = _mm256_loadu_ps(vec + i);
        v = _mm256_mul_ps(v, v_scale);
        _mm256_storeu_ps(vec + i, v);
    }
#endif
    for (; i < head_dim; ++i) {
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

    // 1. Pre-rotation L2 norm
    float norm_sq = 0.0f;
    for (size_t d = 0; d < HeadDim; ++d) {
        norm_sq += key_fp32[d] * key_fp32[d];
    }
    float norm = std::sqrt(norm_sq);
    packed.key_norm = norm;
    if (norm <= 1e-8f) return packed;

    // 2. Rotate copy of key via FWHT: R = (1/sqrt(d)) * H * D
    float rot[HeadDim];
    std::memcpy(rot, key_fp32, HeadDim * sizeof(float));
    fwht_rotate(rot, HeadDim, signs);

    // Normalize rotated vector to unit sphere
    float inv_norm = 1.0f / norm;
    for (size_t d = 0; d < HeadDim; ++d) {
        rot[d] *= inv_norm;
    }

    // 3. 2-bit Coarse Quantization via Codebook: {-1.15, -0.32, +0.32, +1.15} / sqrt(d)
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

    // 4. Quantize coarse indices and compute unprojected residual vector r
    float r[HeadDim];
    float gamma_sq = 0.0f;
    for (size_t d = 0; d < HeadDim; ++d) {
        float x = rot[d];
        uint8_t c = (x < thresholds[0]) ? 0 : ((x < thresholds[1]) ? 1 : ((x < thresholds[2]) ? 2 : 3));

        // Pack 2-bit code into q_coarse
        size_t byte_idx = d / 4;
        size_t bit_offset = (d % 4) * 2;
        packed.q_coarse[byte_idx] |= (c << bit_offset);

        // Residual r = x - recon
        float recon = codebook[c];
        float residual = x - recon;
        r[d] = residual;
        gamma_sq += residual * residual;
    }

    packed.residual_norm = std::sqrt(gamma_sq);

    // 5. Random projection S of residual: s_r = S * r (arXiv:2504.19874 Lemma 4)
    // S = (1/sqrt(d)) * H * D2
    float s_r[HeadDim];
    std::memcpy(s_r, r, HeadDim * sizeof(float));
    fwht_rotate(s_r, HeadDim, proj_signs ? proj_signs : signs);

    // 6. Sign quantization of projected residual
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

    // 1. Coarse dot product
    float coarse_dot = 0.0f;
    for (size_t d = 0; d < HeadDim; ++d) {
        uint8_t c = (packed.q_coarse[d / 4] >> ((d % 4) * 2)) & 0x03;
        float k_c = codebook[c];
        coarse_dot += query_rotated_fp32[d] * k_c;
    }

    // 2. QJL term: <s_y, bits> (+-1 selects: add/sub accumulate)
    float qjl_term = 0.0f;
    for (size_t d = 0; d < HeadDim; ++d) {
        bool bit = (packed.q_qjl[d / 8] >> (d % 8)) & 1;
        qjl_term += bit ? query_projected_fp32[d] : -query_projected_fp32[d];
    }

    // 3. Correction per Lemma 4: gamma * sqrt(pi / (2 * m)) * qjl_term
    constexpr float kPi = 3.14159265358979323846f;
    float m = static_cast<float>(HeadDim);
    float qjl_scale = std::sqrt(kPi / (2.0f * m));
    float correction = packed.residual_norm * qjl_scale * qjl_term;

    float unit_dot_estimate = coarse_dot + correction;
    return unit_dot_estimate * packed.key_norm;
}

template <size_t HeadDim>
static float turboquant_dot_impl(
    const float* query_rotated_fp32,
    const TurboQuantTokenVector<HeadDim>& packed,
    const int8_t* proj_signs = nullptr)
{
    if (!query_rotated_fp32 || packed.key_norm <= 1e-8f) return 0.0f;

    // Real-valued projection of query under S: s_y = S * q_rot (arXiv:2504.19874 Lemma 4)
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

// ============================================================================
// GPTQ (arXiv:2210.17323, manifest id 46, Bucket 2):
// Column-by-column Optimal Brain Quantization with Hessian-inverse error compensation (Alg. 1, Sec. 3).
// ============================================================================
std::vector<float> QuantizationKernel::gptq_quantize_row(
    const std::vector<float>& weights,
    const std::vector<float>& hessian,
    const GptqConfig& cfg
) {
    const size_t n = weights.size();
    if (!cfg.enabled || n == 0 || hessian.size() != n * n) {
        return {};
    }

    // Uniform symmetric quantization grid for `cfg.bits`
    const float max_abs = [&]() {
        float m = 0.0f;
        for (float v : weights) m = std::max(m, std::fabs(v));
        return m > 1e-8f ? m : 1e-8f;
    }();
    const int qmax = (1 << (cfg.bits - 1)) - 1;
    const float scale = max_abs / static_cast<float>(qmax);

    auto quantize_scalar = [&](float val) -> float {
        float q = std::round(val / scale);
        q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q));
        return q * scale;
    };

    // Build damped Hessian H_damped = H + damp * I
    std::vector<double> H(n * n, 0.0);
    double mean_diag = 0.0;
    for (size_t i = 0; i < n; ++i) {
        mean_diag += static_cast<double>(hessian[i * n + i]);
    }
    mean_diag /= static_cast<double>(n);
    const double damp = static_cast<double>(cfg.damp_percent) * (mean_diag > 0.0 ? mean_diag : 1.0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            H[i * n + j] = static_cast<double>(hessian[i * n + j]);
        }
        H[i * n + i] += damp;
    }

    // Compute H^{-1} via Gauss-Jordan elimination
    std::vector<double> H_inv(n * n, 0.0);
    for (size_t i = 0; i < n; ++i) H_inv[i * n + i] = 1.0;

    for (size_t col = 0; col < n; ++col) {
        const double diag = H[col * n + col];
        const double inv_diag = (std::fabs(diag) > 1e-12) ? (1.0 / diag) : 1.0;
        for (size_t j = 0; j < n; ++j) {
            H[col * n + j] *= inv_diag;
            H_inv[col * n + j] *= inv_diag;
        }
        for (size_t row = 0; row < n; ++row) {
            if (row == col) continue;
            const double factor = H[row * n + col];
            if (factor == 0.0) continue;
            for (size_t j = 0; j < n; ++j) {
                H[row * n + j] -= factor * H[col * n + j];
                H_inv[row * n + j] -= factor * H_inv[col * n + j];
            }
        }
    }

    // Sequential column-by-column quantization with error compensation
    std::vector<double> w(weights.begin(), weights.end());
    std::vector<float> q_out(n, 0.0f);
    for (size_t j = 0; j < n; ++j) {
        const double w_j = w[j];
        const double q_j = static_cast<double>(quantize_scalar(static_cast<float>(w_j)));
        q_out[j] = static_cast<float>(q_j);

        const double h_inv_jj = H_inv[j * n + j];
        const double err = (std::fabs(h_inv_jj) > 1e-12) ? ((w_j - q_j) / h_inv_jj) : 0.0;
        for (size_t k = j + 1; k < n; ++k) {
            w[k] -= err * H_inv[j * n + k];
        }
    }
    return q_out;
}

// ============================================================================
// QuaRot (arXiv:2404.00456, manifest id 47, Bucket 2):
// Outlier-free 4-bit inference via randomized Hadamard rotation (Sec. 2-3).
// ============================================================================
float QuantizationKernel::quarot_rotated_dot(
    const std::vector<float>& w,
    const std::vector<float>& x,
    const std::vector<int8_t>& signs,
    const QuaRotConfig& cfg
) {
    const size_t n = w.size();
    if (!cfg.enabled || n == 0 || x.size() != n || signs.size() != n || (n & (n - 1)) != 0) {
        return 0.0f;
    }

    std::vector<float> w_rot = w;
    std::vector<float> x_rot = x;
    fwht_rotate(w_rot.data(), n, signs.data());
    fwht_rotate(x_rot.data(), n, signs.data());

    const int qmax = (1 << (cfg.bits - 1)) - 1;
    auto quantize_vec = [&](const std::vector<float>& v, float& scale_out) -> std::vector<int> {
        float m = 0.0f;
        for (float val : v) m = std::max(m, std::fabs(val));
        scale_out = (m > 1e-8f) ? (m / static_cast<float>(qmax)) : 1e-8f;
        std::vector<int> q(n);
        for (size_t i = 0; i < n; ++i) {
            int qi = static_cast<int>(std::round(v[i] / scale_out));
            q[i] = std::max(-qmax, std::min(qmax, qi));
        }
        return q;
    };

    float sw = 0.0f, sx = 0.0f;
    auto qw = quantize_vec(w_rot, sw);
    auto qx = quantize_vec(x_rot, sx);

    int64_t dot_i = 0;
    for (size_t i = 0; i < n; ++i) {
        dot_i += static_cast<int64_t>(qw[i]) * static_cast<int64_t>(qx[i]);
    }
    return static_cast<float>(dot_i) * sw * sx;
}

// ============================================================================
// SpinQuant (arXiv:2405.16406, manifest id 70, Bucket 2):
// Learned orthogonal rotation (Givens/Cayley) minimizing 4-bit quantization MSE (Sec. 3).
// ============================================================================
std::vector<float> QuantizationKernel::spinquant_optimize_rotation(
    const std::vector<float>& x,
    const SpinQuantConfig& cfg
) {
    const size_t d = x.size();
    if (!cfg.enabled || d < 2) {
        return {};
    }

    // Initialize R = I [d x d]
    std::vector<float> R(d * d, 0.0f);
    for (size_t i = 0; i < d; ++i) R[i * d + i] = 1.0f;

    const int qmax = (1 << (cfg.bits - 1)) - 1;
    auto quant_mse = [&](const std::vector<float>& R_mat) -> float {
        std::vector<float> y(d, 0.0f);
        float max_abs = 1e-8f;
        for (size_t i = 0; i < d; ++i) {
            float acc = 0.0f;
            for (size_t j = 0; j < d; ++j) acc += R_mat[i * d + j] * x[j];
            y[i] = acc;
            max_abs = std::max(max_abs, std::fabs(acc));
        }
        const float scale = max_abs / static_cast<float>(qmax);
        float mse = 0.0f;
        for (size_t i = 0; i < d; ++i) {
            float q = std::round(y[i] / scale);
            q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q)) * scale;
            float diff = y[i] - q;
            mse += diff * diff;
        }
        return mse;
    };

    float best_mse = quant_mse(R);
    // Coordinate Givens rotation search on the Stiefel/orthogonal manifold
    for (int step = 0; step < cfg.steps; ++step) {
        bool improved = false;
        const float theta = cfg.lr * std::pow(0.95f, static_cast<float>(step));
        for (size_t p = 0; p < d; ++p) {
            for (size_t q = p + 1; q < d; ++q) {
                for (float sgn : {1.0f, -1.0f}) {
                    const float c = std::cos(sgn * theta);
                    const float s = std::sin(sgn * theta);
                    std::vector<float> R_cand = R;
                    for (size_t k = 0; k < d; ++k) {
                        const float rp = R[p * d + k];
                        const float rq = R[q * d + k];
                        R_cand[p * d + k] = c * rp - s * rq;
                        R_cand[q * d + k] = s * rp + c * rq;
                    }
                    const float mse_cand = quant_mse(R_cand);
                    if (mse_cand < best_mse) {
                        best_mse = mse_cand;
                        R = std::move(R_cand);
                        improved = true;
                    }
                }
            }
        }
        if (!improved) break;
    }
    return R;
}

// ============================================================================
// KurTail (arXiv:2503.01483, manifest id 69, Bucket 2):
// Kurtosis-guided outlier clipping for low-bit LLM quantization (Sec. 3).
// ============================================================================
float QuantizationKernel::compute_kurtosis(const std::vector<float>& x) {
    const size_t n = x.size();
    if (n < 2) return 0.0f;
    double mean = 0.0;
    for (float v : x) mean += v;
    mean /= static_cast<double>(n);

    double m2 = 0.0, m4 = 0.0;
    for (float v : x) {
        double d = v - mean;
        double d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    m2 /= static_cast<double>(n);
    m4 /= static_cast<double>(n);
    if (m2 < 1e-12) return 0.0f;
    return static_cast<float>(m4 / (m2 * m2));
}

std::vector<float> QuantizationKernel::kurtail_quantize(
    const std::vector<float>& x,
    const KurTailConfig& cfg
) {
    if (!cfg.enabled || x.empty()) {
        return {};
    }
    const float kurt = compute_kurtosis(x);
    float max_abs = 1e-8f;
    for (float v : x) max_abs = std::max(max_abs, std::fabs(v));

    const float clip_max = (kurt > cfg.kurtosis_threshold) ? (max_abs * cfg.clip_ratio) : max_abs;
    const int qmax = (1 << (cfg.bits - 1)) - 1;
    const float scale = clip_max / static_cast<float>(qmax);

    std::vector<float> out(x.size(), 0.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        float clamped = std::max(-clip_max, std::min(clip_max, x[i]));
        float q = std::round(clamped / scale);
        q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q));
        out[i] = q * scale;
    }
    return out;
}

// ============================================================================
// ButterflyQuant (arXiv:2509.09679, manifest id 57, Bucket 2):
// Orthogonal butterfly Givens-network transform + low-bit quantization (Sec. 3).
// ============================================================================
std::vector<float> QuantizationKernel::butterfly_transform(
    const std::vector<float>& x,
    const ButterflyQuantConfig& cfg
) {
    const size_t n = x.size();
    if (!cfg.enabled || n == 0 || (n & (n - 1)) != 0) {
        return {};
    }
    std::vector<float> y = x;
    const float c = std::cos(cfg.angle);
    const float s = std::sin(cfg.angle);
    for (size_t stride = 1; stride < n; stride <<= 1) {
        for (size_t base = 0; base < n; base += (stride << 1)) {
            for (size_t j = 0; j < stride; ++j) {
                const float a = y[base + j];
                const float b = y[base + j + stride];
                y[base + j]          = c * a - s * b;
                y[base + j + stride] = s * a + c * b;
            }
        }
    }
    return y;
}

std::vector<float> QuantizationKernel::butterfly_quantize(
    const std::vector<float>& x,
    const ButterflyQuantConfig& cfg
) {
    auto y = butterfly_transform(x, cfg);
    if (y.empty()) return {};
    float max_abs = 1e-8f;
    for (float v : y) max_abs = std::max(max_abs, std::fabs(v));
    const int qmax = (1 << (cfg.bits - 1)) - 1;
    const float scale = max_abs / static_cast<float>(qmax);
    for (float& v : y) {
        float q = std::round(v / scale);
        q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q));
        v = q * scale;
    }
    return y;
}

// ============================================================================
// Minimize Quantization Output Error with Bias Compensation (arXiv:2404.01892, manifest id 53, Bucket 2):
// Activation-weighted bias compensation for unbiased quantized linear outputs (Sec. 3).
// ============================================================================
float QuantizationKernel::compute_bias_compensation(
    const std::vector<float>& w,
    const std::vector<float>& mean_x,
    const BiasCompQuantConfig& cfg,
    std::vector<float>& q_w_out
) {
    if (!cfg.enabled || w.empty() || w.size() != mean_x.size()) {
        q_w_out.clear();
        return 0.0f;
    }
    float max_abs = 1e-8f;
    for (float v : w) max_abs = std::max(max_abs, std::fabs(v));
    const int qmax = (1 << (cfg.bits - 1)) - 1;
    const float scale = max_abs / static_cast<float>(qmax);

    q_w_out.resize(w.size());
    double delta_b = 0.0;
    for (size_t i = 0; i < w.size(); ++i) {
        float q = std::round(w[i] / scale);
        q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q)) * scale;
        q_w_out[i] = q;
        delta_b += static_cast<double>(w[i] - q) * static_cast<double>(mean_x[i]);
    }
    return static_cast<float>(delta_b);
}

// ============================================================================
// CoreQ (arXiv:2602.05902, manifest id 51, Bucket 2):
// Mismatch-corrected successive rounding for LLM quantization (Sec. 3).
// ============================================================================
std::vector<float> QuantizationKernel::coreq_successive_round(
    const std::vector<float>& w,
    const std::vector<float>& x,
    const CoreQConfig& cfg
) {
    const size_t n = w.size();
    if (!cfg.enabled || n == 0 || x.size() != n) {
        return {};
    }
    float max_abs = 1e-8f;
    for (float v : w) max_abs = std::max(max_abs, std::fabs(v));
    const int qmax = (1 << (cfg.bits - 1)) - 1;
    const float scale = max_abs / static_cast<float>(qmax);

    auto quant_scalar = [&](float val) -> float {
        float q = std::round(val / scale);
        q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q));
        return q * scale;
    };

    std::vector<float> q(n, 0.0f);
    for (size_t i = 0; i < n; ++i) q[i] = quant_scalar(w[i]);

    // Successive mismatch correction: adjust each coordinate to minimize |<w - q, x>|
    for (int r = 0; r < cfg.num_rounds; ++r) {
        double mismatch = 0.0;
        for (size_t i = 0; i < n; ++i) mismatch += static_cast<double>(w[i] - q[i]) * x[i];
        for (size_t i = 0; i < n; ++i) {
            if (std::fabs(x[i]) < 1e-8f) continue;
            float target_q = q[i] + static_cast<float>(mismatch / x[i]);
            float cand = quant_scalar(target_q);
            double new_mismatch = mismatch - static_cast<double>(cand - q[i]) * x[i];
            if (std::fabs(new_mismatch) < std::fabs(mismatch)) {
                q[i] = cand;
                mismatch = new_mismatch;
            }
        }
    }
    return q;
}

// ============================================================================
// MosaicQuant (arXiv:2606.15652, manifest id 64, Bucket 2):
// Inlier-outlier disaggregation for unified 4-bit LLM quantization (Sec. 3).
// ============================================================================
std::vector<float> QuantizationKernel::mosaic_quantize(
    const std::vector<float>& x,
    const MosaicQuantConfig& cfg
) {
    const size_t n = x.size();
    if (!cfg.enabled || n == 0) {
        return {};
    }
    std::vector<std::pair<float, size_t>> mag(n);
    for (size_t i = 0; i < n; ++i) mag[i] = {std::fabs(x[i]), i};
    const size_t k_out = std::min(n, static_cast<size_t>(std::floor(static_cast<float>(n) * cfg.outlier_ratio)));
    if (k_out > 0) {
        std::partial_sort(mag.begin(), mag.begin() + k_out, mag.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
    }
    std::vector<bool> is_outlier(n, false);
    for (size_t i = 0; i < k_out; ++i) is_outlier[mag[i].second] = true;

    float inlier_max = 1e-8f;
    for (size_t i = 0; i < n; ++i) {
        if (!is_outlier[i]) inlier_max = std::max(inlier_max, std::fabs(x[i]));
    }
    const int qmax = (1 << (cfg.bits - 1)) - 1;
    const float scale = inlier_max / static_cast<float>(qmax);

    std::vector<float> out(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        if (is_outlier[i]) {
            out[i] = x[i];
        } else {
            float q = std::round(x[i] / scale);
            q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q));
            out[i] = q * scale;
        }
    }
    return out;
}

// ============================================================================
// SpectrumQuant (arXiv:2610.20303, manifest id 58, Bucket 2):
// Spectral variance alignment + low-bit quantization (Sec. 3).
// ============================================================================
std::vector<float> QuantizationKernel::spectrum_align_quantize(
    const std::vector<float>& x,
    const std::vector<float>& channel_scales,
    const SpectrumQuantConfig& cfg
) {
    const size_t n = x.size();
    if (!cfg.enabled || n == 0 || channel_scales.size() != n) {
        return {};
    }
    std::vector<float> aligned(n, 0.0f);
    float max_abs = 1e-8f;
    for (size_t i = 0; i < n; ++i) {
        float s = std::max(1e-6f, channel_scales[i]);
        aligned[i] = x[i] / s;
        max_abs = std::max(max_abs, std::fabs(aligned[i]));
    }
    const int qmax = (1 << (cfg.bits - 1)) - 1;
    const float q_scale = max_abs / static_cast<float>(qmax);
    std::vector<float> out(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        float q = std::round(aligned[i] / q_scale);
        q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q));
        out[i] = (q * q_scale) * std::max(1e-6f, channel_scales[i]);
    }
    return out;
}

// ============================================================================
// BTC-LLM (arXiv:2506.12040, manifest id 62, Bucket 2):
// Sub-1-bit LLM quantization via binary codebook matching (Sec. 3).
// ============================================================================
std::vector<float> QuantizationKernel::btc_sub1bit_quantize(
    const std::vector<float>& w,
    const std::vector<std::vector<float>>& binary_codebook,
    const BtcLlmConfig& cfg
) {
    if (!cfg.enabled || w.empty() || binary_codebook.empty() || cfg.block_size == 0 ||
        (w.size() % cfg.block_size) != 0) {
        return {};
    }
    std::vector<float> out(w.size(), 0.0f);
    for (size_t start = 0; start < w.size(); start += cfg.block_size) {
        double best_err = std::numeric_limits<double>::infinity();
        size_t best_c = 0;
        float best_alpha = 1.0f;
        for (size_t c = 0; c < binary_codebook.size(); ++c) {
            const auto& pat = binary_codebook[c];
            if (pat.size() != cfg.block_size) continue;
            double dot = 0.0, pat2 = 0.0;
            for (size_t j = 0; j < cfg.block_size; ++j) {
                dot += w[start + j] * pat[j];
                pat2 += pat[j] * pat[j];
            }
            float alpha = (pat2 > 1e-12) ? static_cast<float>(dot / pat2) : 0.0f;
            double err = 0.0;
            for (size_t j = 0; j < cfg.block_size; ++j) {
                double d = w[start + j] - alpha * pat[j];
                err += d * d;
            }
            if (err < best_err) {
                best_err = err;
                best_c = c;
                best_alpha = alpha;
            }
        }
        for (size_t j = 0; j < cfg.block_size; ++j) {
            out[start + j] = best_alpha * binary_codebook[best_c][j];
        }
    }
    return out;
}

// ============================================================================
// WINDQuant (arXiv:2605.26660, manifest id 61, Bucket 2):
// Global mixed-precision bitwidth allocation ({2, 4, 8}-bit) under avg_bits budget (Sec. 3).
// ============================================================================
std::vector<int> QuantizationKernel::windquant_allocate_layer_bits(
    const std::vector<float>& layer_sensitivities,
    const WINDQuantConfig& cfg
) {
    const size_t L = layer_sensitivities.size();
    if (!cfg.enabled || L == 0) {
        return {};
    }
    std::vector<int> bits(L, 2);
    size_t budget = static_cast<size_t>(std::floor(cfg.avg_bits * static_cast<float>(L)));
    size_t used = 2 * L;

    std::vector<std::pair<float, size_t>> ranked;
    ranked.reserve(L);
    for (size_t l = 0; l < L; ++l) ranked.emplace_back(layer_sensitivities[l], l);
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    // Upgrade top layers 2 -> 4 (+2 bits), then 4 -> 8 (+4 bits)
    for (const auto& r : ranked) {
        if (used + 2 <= budget) {
            bits[r.second] = 4;
            used += 2;
        }
    }
    for (const auto& r : ranked) {
        if (bits[r.second] == 4 && used + 4 <= budget) {
            bits[r.second] = 8;
            used += 4;
        }
    }
    return bits;
}

// ============================================================================
// FP4 Quantization (arXiv:2501.17116, manifest id 54, Bucket 2):
// Block-scaled E2M1 FP4 quantization & dequantization (Sec. 3).
// ============================================================================
std::vector<float> QuantizationKernel::fp4_e2m1_quantize(
    const std::vector<float>& x,
    const FP4Config& cfg
) {
    if (!cfg.enabled || x.empty() || cfg.block_size == 0) {
        return {};
    }
    static constexpr float kE2M1Grid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    std::vector<float> out(x.size(), 0.0f);
    for (size_t start = 0; start < x.size(); start += cfg.block_size) {
        const size_t end = std::min(x.size(), start + cfg.block_size);
        float max_abs = 1e-8f;
        for (size_t i = start; i < end; ++i) max_abs = std::max(max_abs, std::fabs(x[i]));
        const float scale = max_abs / 6.0f;
        for (size_t i = start; i < end; ++i) {
            float v_norm = std::fabs(x[i]) / scale;
            float best_g = kE2M1Grid[0];
            float best_d = std::fabs(v_norm - best_g);
            for (int g = 1; g < 8; ++g) {
                float d = std::fabs(v_norm - kE2M1Grid[g]);
                if (d < best_d) {
                    best_d = d;
                    best_g = kE2M1Grid[g];
                }
            }
            out[i] = (x[i] >= 0.0f ? best_g : -best_g) * scale;
        }
    }
    return out;
}

// ============================================================================
// WUSH (arXiv:2512.00956, manifest id 50, Bucket 2):
// Weighted/scaled Hadamard adaptive transform for low-bit quantization (Sec. 3).
// ============================================================================
std::vector<float> QuantizationKernel::wush_adaptive_quantize(
    const std::vector<float>& x,
    const std::vector<float>& diag_scales,
    const std::vector<int8_t>& signs,
    const WushConfig& cfg
) {
    const size_t n = x.size();
    if (!cfg.enabled || n == 0 || diag_scales.size() != n || signs.size() != n || (n & (n - 1)) != 0) {
        return {};
    }
    std::vector<float> y(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        y[i] = x[i] / std::max(1e-6f, diag_scales[i]);
    }
    fwht_rotate(y.data(), n, signs.data());

    float max_abs = 1e-8f;
    for (float v : y) max_abs = std::max(max_abs, std::fabs(v));
    const int qmax = (1 << (cfg.bits - 1)) - 1;
    const float q_scale = max_abs / static_cast<float>(qmax);
    for (float& v : y) {
        float q = std::round(v / q_scale);
        q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q));
        v = q * q_scale;
    }

    // Inverse FWHT (transpose with same signs) and rescale by diag_scales
    std::vector<int8_t> ones(n, 1);
    fwht_rotate(y.data(), n, ones.data());
    for (size_t i = 0; i < n; ++i) {
        y[i] = (y[i] * static_cast<float>(signs[i])) * std::max(1e-6f, diag_scales[i]);
    }
    return y;
}

// ============================================================================
// Less Random, More Incoherent: Greedy Hadamard Alignment for LLM Quantization
// (arXiv:2612.01389, manifest id 49, Bucket 2): greedy sign-flip alignment minimizing L_inf.
// ============================================================================
bool greedy_hadamard_align(
    std::vector<float>& x,
    const GreedyHadamardConfig& cfg
) {
    const size_t n = x.size();
    if (!cfg.enabled || n == 0 || (n & (n - 1)) != 0) {
        return false;
    }
    std::vector<int8_t> signs(n, 1);
    auto eval_linf = [&](const std::vector<int8_t>& s) {
        std::vector<float> tmp = x;
        fwht_rotate(tmp.data(), n, s.data());
        float m = 0.0f;
        for (float v : tmp) m = std::max(m, std::fabs(v));
        return m;
    };

    float best_linf = eval_linf(signs);
    for (size_t iter = 0; iter < cfg.max_iters; ++iter) {
        bool improved = false;
        for (size_t i = 0; i < n; ++i) {
            signs[i] = static_cast<int8_t>(-signs[i]);
            float cand = eval_linf(signs);
            if (cand < best_linf - 1e-6f) {
                best_linf = cand;
                improved = true;
            } else {
                signs[i] = static_cast<int8_t>(-signs[i]);
            }
        }
        if (!improved) break;
    }
    fwht_rotate(x.data(), n, signs.data());
    return true;
}

// ============================================================================
// The Geometry of LLM Quantization: GPTQ as Babai's Nearest Plane Algorithm
// (arXiv:2507.18553, manifest id 52, Bucket 2): back-substitution nearest-plane rounding.
// ============================================================================
std::vector<float> babai_nearest_plane_quantize(
    const std::vector<float>& w,
    const std::vector<float>& upper_tri_R,
    const BabaiGPTQConfig& cfg
) {
    const size_t n = w.size();
    if (!cfg.enabled || n == 0 || upper_tri_R.size() != n * n || cfg.bits < 2 || cfg.bits > 8) {
        return {};
    }
    float max_abs = 1e-8f;
    for (float v : w) max_abs = std::max(max_abs, std::fabs(v));
    const int qmax = (1 << (cfg.bits - 1)) - 1;
    const float scale = max_abs / static_cast<float>(qmax);

    std::vector<float> q(n, 0.0f);
    for (size_t idx = n; idx-- > 0;) {
        float diag = upper_tri_R[idx * n + idx];
        if (std::fabs(diag) < 1e-8f) diag = (diag >= 0.0f ? 1e-8f : -1e-8f);
        float corr = 0.0f;
        for (size_t j = idx + 1; j < n; ++j) {
            corr += (upper_tri_R[idx * n + j] / diag) * (q[j] - w[j]);
        }
        float target = w[idx] - corr;
        float qi = std::round(target / scale);
        qi = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), qi));
        q[idx] = qi * scale;
    }
    return q;
}

// ============================================================================
// REAL-Q: E2E LLM Quantization via Dynamic Gradient Descent (arXiv:2609.00049, manifest id 55, Bucket 2):
// Dynamic gradient-descent optimization of quantization scale factor.
// ============================================================================
float realq_optimize_scale(
    const std::vector<float>& w,
    const RealQConfig& cfg
) {
    if (!cfg.enabled || w.empty() || cfg.bits < 2 || cfg.bits > 8) {
        return 0.0f;
    }
    float max_abs = 1e-8f;
    for (float v : w) max_abs = std::max(max_abs, std::fabs(v));
    const int qmax = (1 << (cfg.bits - 1)) - 1;
    float s = max_abs / static_cast<float>(qmax);

    auto mse_fn = [&](float scale) {
        double err = 0.0;
        for (float v : w) {
            float q = std::round(v / scale);
            q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q));
            double d = static_cast<double>(q * scale - v);
            err += d * d;
        }
        return static_cast<float>(err / static_cast<double>(w.size()));
    };

    const float s0 = s;
    const float eps = std::max(1e-5f, s * 1e-3f);
    for (size_t step = 0; step < cfg.steps; ++step) {
        float l_plus = mse_fn(s + eps);
        float l_minus = mse_fn(std::max(1e-6f, s - eps));
        float grad = (l_plus - l_minus) / (2.0f * eps);
        s = std::max(1e-6f, s - cfg.lr * grad);
    }
    // Piecewise-constant MSE (rounding) can make finite-difference GD stall or
    // overshoot; never return a scale worse than the max-abs initialization.
    if (mse_fn(s) > mse_fn(s0)) s = s0;
    return s;
}


// ============================================================================
// Systematic Quantization Characterization (arXiv:2508.16712, id 56, Bucket 2)
// ============================================================================
std::vector<double> quant_characterization_errors(
    const std::vector<float>& w,
    const QuantCharConfig& cfg
) {
    if (!cfg.enabled || w.empty()) return {};
    std::vector<double> errors;
    float max_abs = 0.0f;
    for (float v : w) max_abs = std::max(max_abs, std::fabs(v));
    for (int bits : cfg.bits_list) {
        if (bits < 1 || bits > 30) continue;
        const int qmax = (1 << (bits - 1)) - 1;
        const float scale = (qmax > 0) ? max_abs / static_cast<float>(qmax) : max_abs;
        double err = 0.0;
        for (float v : w) {
            float q = (scale > 0.0f) ? std::round(v / scale) : 0.0f;
            q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q));
            const double d = static_cast<double>(q * scale - v);
            err += d * d;
        }
        errors.push_back(err / static_cast<double>(w.size()));
    }
    return errors;
}

int quant_characterization_select_bits(
    const std::vector<float>& w,
    const QuantCharConfig& cfg
) {
    if (!cfg.enabled) return 0;
    const auto errors = quant_characterization_errors(w, cfg);
    if (errors.empty()) return 0;
    int best = 0;
    double best_score = 0.0;
    for (size_t i = 0; i < errors.size(); ++i) {
        const double score = errors[i] * (1.0 + static_cast<double>(cfg.bits_penalty) * cfg.bits_list[i]);
        if (i == 0 || score < best_score) { best_score = score; best = static_cast<int>(i); }
    }
    return cfg.bits_list[best];
}


// ============================================================================
// Exploiting LLM Quantization (arXiv:2405.18137, id 59, Bucket 2)
// ============================================================================
std::vector<int> exploit_outlier_channel_bits(
    const std::vector<float>& w,
    size_t channels,
    const ExploitOutlierConfig& cfg
) {
    if (channels == 0 || w.empty() || w.size() % channels != 0) return {};
    const size_t per = w.size() / channels;
    std::vector<float> peak(channels, 0.0f);
    for (size_t c = 0; c < channels; ++c)
        for (size_t i = 0; i < per; ++i)
            peak[c] = std::max(peak[c], std::fabs(w[c * per + i]));
    std::vector<int> bits(channels, cfg.base_bits);
    if (!cfg.enabled) return bits;
    float mean_peak = 0.0f;
    for (float p : peak) mean_peak += p;
    mean_peak /= static_cast<float>(channels);
    const float threshold = cfg.outlier_ratio * mean_peak;
    for (size_t c = 0; c < channels; ++c)
        if (peak[c] > threshold) bits[c] = cfg.base_bits + cfg.extra_bits;
    return bits;
}


// ============================================================================
// Progressive Residual-Sign Quantization (arXiv:2611.31089, id 60, Bucket 2)
// ============================================================================
std::vector<float> progressive_residual_sign_quantize(
    const std::vector<float>& w,
    const ProgressiveResidualConfig& cfg
) {
    if (!cfg.enabled) return w;
    std::vector<float> approx(w.size(), 0.0f);
    std::vector<float> residual = w;
    for (size_t stage = 0; stage < cfg.stages; ++stage) {
        double mean_abs = 0.0;
        for (float r : residual) mean_abs += std::fabs(static_cast<double>(r));
        mean_abs /= static_cast<double>(std::max<size_t>(1, residual.size()));
        const float scale = static_cast<float>(mean_abs);
        if (scale <= 0.0f) break;
        for (size_t i = 0; i < residual.size(); ++i) {
            const float step = (residual[i] >= 0.0f) ? scale : -scale;
            approx[i] += step;
            residual[i] = w[i] - approx[i];
        }
    }
    return approx;
}


// ============================================================================
// SBVR BitVector Representation (arXiv:2509.18172, id 63, Bucket 2)
// ============================================================================
std::vector<std::vector<int>> sbvr_bitplanes(
    const std::vector<float>& w,
    const SbvrConfig& cfg
) {
    if (!cfg.enabled || w.empty() || cfg.bits < 1 || cfg.bits > 30) return {};
    float max_abs = 0.0f;
    for (float v : w) max_abs = std::max(max_abs, std::fabs(v));
    const int qmax = (1 << (cfg.bits - 1)) - 1;
    const float scale = (qmax > 0 && max_abs > 0.0f) ? max_abs / static_cast<float>(qmax) : 1.0f;
    const int offset = 1 << (cfg.bits - 1);
    std::vector<std::vector<int>> planes(
        static_cast<size_t>(cfg.bits), std::vector<int>(w.size(), 0));
    for (size_t i = 0; i < w.size(); ++i) {
        int q = static_cast<int>(std::round(w[i] / scale));
        q = std::max(-offset, std::min(qmax, q));
        const int code = q + offset;
        for (int b = 0; b < cfg.bits; ++b)
            planes[static_cast<size_t>(b)][i] = (code >> b) & 1;
    }
    return planes;
}


// ============================================================================
// Activation Denoising (arXiv:2610.07522, id 65, Bucket 2)
// ============================================================================
std::vector<float> activation_denoise(
    const std::vector<float>& x,
    const ActivationDenoiseConfig& cfg
) {
    if (!cfg.enabled) return x;
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const float a = std::fabs(x[i]);
        const float shrunk = std::max(0.0f, a - cfg.noise_sigma);
        out[i] = (x[i] < 0.0f) ? -shrunk : shrunk;
    }
    return out;
}


// ============================================================================
// Geometry-Preserving Binary Alignment (arXiv:2512.21651, id 66, Bucket 2)
// ============================================================================
std::vector<float> geometry_preserving_binary_quantize(
    const std::vector<float>& w,
    const GeometryPreservingConfig& cfg
) {
    if (!cfg.enabled || w.empty()) return w;
    double dot = 0.0;
    for (float v : w) dot += (v < 0.0f ? -1.0 : 1.0) * static_cast<double>(v);
    const float alpha = std::max(0.0f, static_cast<float>(dot / static_cast<double>(w.size())));
    std::vector<float> out(w.size());
    for (size_t i = 0; i < w.size(); ++i) out[i] = (w[i] < 0.0f ? -alpha : alpha);
    return out;
}


// ============================================================================
// Influence-Inspired Spectral Rotations (arXiv:2605.25203, id 67, Bucket 2)
// ============================================================================
std::vector<float> spectral_rotation_quantize(
    const std::vector<float>& w,
    const SpectralRotationConfig& cfg
) {
    if (!cfg.enabled || w.empty()) return w;
    const float inv_sqrt2 = 0.70710678f;
    std::vector<float> rot = w;
    for (size_t i = 0; i + 1 < rot.size(); i += 2) {
        const float a = w[i], b = w[i + 1];
        rot[i] = (a + b) * inv_sqrt2;
        rot[i + 1] = (a - b) * inv_sqrt2;
    }
    float max_abs = 0.0f;
    for (float v : rot) max_abs = std::max(max_abs, std::fabs(v));
    const int qmax = (1 << std::max(1, cfg.bits - 1)) - 1;
    const float scale = (qmax > 0 && max_abs > 0.0f) ? max_abs / static_cast<float>(qmax) : 1.0f;
    std::vector<float> out(rot.size());
    for (size_t i = 0; i < rot.size(); ++i) {
        float q = std::round(rot[i] / scale);
        q = std::max(static_cast<float>(-qmax), std::min(static_cast<float>(qmax), q));
        out[i] = q * scale;
    }
    return out;
}


// ============================================================================
// Quantization Trade-off Selection (arXiv:2606.27205, id 68, Bucket 2)
// ============================================================================
int quant_tradeoff_select(
    const std::vector<float>& errors,
    const std::vector<float>& latencies_s,
    const std::vector<float>& energies_j,
    const QuantTradeoffConfig& cfg
) {
    if (!cfg.enabled) return -1;
    const size_t n = errors.size();
    if (n == 0 || latencies_s.size() != n || energies_j.size() != n) return -1;
    auto max_of = [](const std::vector<float>& v) {
        float m = 0.0f;
        for (float x : v) m = std::max(m, x);
        return (m > 0.0f) ? m : 1.0f;
    };
    const float me = max_of(errors), ml = max_of(latencies_s), mn = max_of(energies_j);
    int best = -1;
    float best_score = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float score = cfg.w_error * errors[i] / me
                          + cfg.w_latency * latencies_s[i] / ml
                          + cfg.w_energy * energies_j[i] / mn;
        if (best < 0 || score < best_score) { best_score = score; best = static_cast<int>(i); }
    }
    return best;
}

} // namespace nexus