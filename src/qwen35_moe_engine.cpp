#include "qwen35_moe_engine.hpp"
#include "transformer_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_WIN32) || defined(_WIN64)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
using CudaLibHandle = HMODULE;
#define NX_CU_LOAD(n) LoadLibraryA(n)
#define NX_CU_SYM(h, s) GetProcAddress(h, s)
#define NX_CU_FREE(h) FreeLibrary(h)
#else
#include <dlfcn.h>
using CudaLibHandle = void*;
#define NX_CU_LOAD(n) dlopen(n, RTLD_LAZY | RTLD_LOCAL)
#define NX_CU_SYM(h, s) dlsym(h, s)
#define NX_CU_FREE(h) dlclose(h)
#endif

namespace nexus {

namespace {

inline float sigmoid_f32(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x))) : (std::exp(x) / (1.0f + std::exp(x)));
}

inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : std::log1pf(std::exp(x));
}

inline uint32_t read_attr_u32(const ModelMetadata& meta, const std::string& key, uint32_t fallback) {
    auto it = meta.custom_attributes.find(key);
    if (it == meta.custom_attributes.end()) return fallback;
    try {
        uint64_t v = std::stoull(it->second);
        return v > 0 ? static_cast<uint32_t>(v) : fallback;
    } catch (...) {
        return fallback;
    }
}

inline float read_attr_f32(const ModelMetadata& meta, const std::string& key, float fallback) {
    auto it = meta.custom_attributes.find(key);
    if (it == meta.custom_attributes.end()) return fallback;
    try {
        float v = std::stof(it->second);
        return v > 0.0f ? v : fallback;
    } catch (...) {
        return fallback;
    }
}

static std::string current_module_dir() {
#if defined(_WIN32) || defined(_WIN64)
    HMODULE mod = nullptr;
    if (!GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCSTR>(&current_module_dir),
            &mod) || !mod) {
        return "";
    }
    char buf[1024] = {0};
    DWORD n = GetModuleFileNameA(mod, buf, static_cast<DWORD>(sizeof(buf) - 1));
    if (n == 0) return "";
    std::string p(buf, n);
    size_t pos = p.find_last_of("\\/");
    return (pos == std::string::npos) ? "" : p.substr(0, pos);
#else
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&current_module_dir), &info) == 0 || !info.dli_fname) return "";
    std::string p(info.dli_fname);
    size_t pos = p.find_last_of('/');
    return (pos == std::string::npos) ? "" : p.substr(0, pos);
#endif
}

static void dequant_embd_row(const void* raw, DataType dt, size_t tok, size_t dim, float* out) {
    if (!raw || !out) return;
    if (dt == DataType::GGUF_Q8_0) {
        const size_t bpr = dim / 32;
        QuantizationKernel::dequantize_row_q8_0(static_cast<const BlockQ8_0*>(raw) + tok * bpr, out, dim);
    } else if (dt == DataType::FP16) {
        const uint16_t* p = static_cast<const uint16_t*>(raw) + tok * dim;
        for (size_t i = 0; i < dim; ++i) out[i] = QuantizationKernel::fp16_to_fp32(p[i]);
    } else if (dt == DataType::BF16) {
        const uint16_t* p = static_cast<const uint16_t*>(raw) + tok * dim;
        for (size_t i = 0; i < dim; ++i) out[i] = QuantizationKernel::bf16_to_fp32(p[i]);
    } else if (dt == DataType::FP32) {
        std::memcpy(out, static_cast<const float*>(raw) + tok * dim, dim * sizeof(float));
    } else if (dt == DataType::MXFP4) {
        const size_t bpr = dim / 32;
        QuantizationKernel::dequantize_row_mxfp4(static_cast<const BlockMXFP4*>(raw) + tok * bpr, out, dim);
    }
}

static void rms_norm_cpu(const float* x, const float* w, float* out, size_t dim, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < dim; ++i) ss += static_cast<double>(x[i]) * x[i];
    float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + static_cast<double>(eps)));
    for (size_t i = 0; i < dim; ++i) out[i] = x[i] * inv * w[i];
}

static void apply_neox_partial_rope_cpu(float* vec, size_t num_heads, size_t head_dim, size_t rotary_dim, size_t pos, float base) {
    const size_t half_rot = rotary_dim / 2;
    for (size_t h = 0; h < num_heads; ++h) {
        float* x = vec + h * head_dim;
        for (size_t d = 0; d < half_rot; ++d) {
            float inv_freq = std::pow(base, -static_cast<float>(2 * d) / static_cast<float>(rotary_dim));
            float theta = static_cast<float>(pos) * inv_freq;
            float c = std::cos(theta), s = std::sin(theta);
            float x0 = x[d], x1 = x[d + half_rot];
            x[d] = x0 * c - x1 * s;
            x[d + half_rot] = x1 * c + x0 * s;
        }
    }
}

static void cpu_gemv_dispatch(const void* W, DataType dt, const float* x, float* y, size_t rows, size_t cols) {
    TransformerOps::matmul_vec_dispatch(W, dt, x, y, rows, cols);
}

static inline float fp16_to_f32_fast(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return QuantizationKernel::fp16_to_fp32(h);
#endif
}

// Inline single-row GGUF Q8_0 dot product (AVX-512F+BW Zen4 -> AVX2+FMA -> scalar).
static inline float dot_q8_0_f32_row_inline(const BlockQ8_0* row, const float* x, size_t nb) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    size_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (b + 6 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(row + b + 6), _MM_HINT_T0);
        }
        const __m512 sc0 = _mm512_set1_ps(fp16_to_f32_fast(row[b].d));
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs + 16));
        const float* xp0 = x + b * 32;
        __m512 d0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo0)), _mm512_loadu_ps(xp0));
        d0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi0)), _mm512_loadu_ps(xp0 + 16), d0);
        acc0 = _mm512_fmadd_ps(sc0, d0, acc0);

        const __m512 sc1 = _mm512_set1_ps(fp16_to_f32_fast(row[b + 1].d));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 1].qs));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 1].qs + 16));
        const float* xp1 = xp0 + 32;
        __m512 d1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo1)), _mm512_loadu_ps(xp1));
        d1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi1)), _mm512_loadu_ps(xp1 + 16), d1);
        acc1 = _mm512_fmadd_ps(sc1, d1, acc1);
    }
    for (; b < nb; ++b) {
        const __m512 sc = _mm512_set1_ps(fp16_to_f32_fast(row[b].d));
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs + 16));
        const float* xp = x + b * 32;
        __m512 d = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), _mm512_loadu_ps(xp));
        d = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), _mm512_loadu_ps(xp + 16), d);
        acc0 = _mm512_fmadd_ps(sc, d, acc0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif defined(NEXUS_HAVE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < nb; ++b) {
        const __m256 sc = _mm256_set1_ps(fp16_to_f32_fast(row[b].d));
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs + 16));
        const float* xp = x + b * 32;
        __m256 d = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xp));
        d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(xp + 8), d);
        d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xp + 16), d);
        d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(xp + 24), d);
        acc = _mm256_fmadd_ps(sc, d, acc);
    }
    alignas(32) float a[8];
    _mm256_store_ps(a, acc);
    return (a[0] + a[1]) + (a[2] + a[3]) + (a[4] + a[5]) + (a[6] + a[7]);
#else
    float out = 0.0f;
    QuantizationKernel::fused_gemv_q8_0(row, x, &out, 1, nb * 32);
    return out;
#endif
}

static inline void dot_q8_0_gate_up_row_inline(
    const BlockQ8_0* g_row,
    const BlockQ8_0* u_row,
    const float* x,
    size_t nb,
    float& out_g,
    float& out_u
) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    __m512 acc_g = _mm512_setzero_ps();
    __m512 acc_u = _mm512_setzero_ps();
    for (size_t b = 0; b < nb; ++b) {
        const float* xp = x + b * 32;
        const __m512 x0 = _mm512_loadu_ps(xp);
        const __m512 x1 = _mm512_loadu_ps(xp + 16);

        const __m512 sc_g = _mm512_set1_ps(fp16_to_f32_fast(g_row[b].d));
        const __m128i lo_g = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_row[b].qs));
        const __m128i hi_g = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_row[b].qs + 16));
        __m512 dg = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_g)), x0);
        dg = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_g)), x1, dg);
        acc_g = _mm512_fmadd_ps(sc_g, dg, acc_g);

        const __m512 sc_u = _mm512_set1_ps(fp16_to_f32_fast(u_row[b].d));
        const __m128i lo_u = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_row[b].qs));
        const __m128i hi_u = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_row[b].qs + 16));
        __m512 du = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_u)), x0);
        du = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_u)), x1, du);
        acc_u = _mm512_fmadd_ps(sc_u, du, acc_u);
    }
    out_g = _mm512_reduce_add_ps(acc_g);
    out_u = _mm512_reduce_add_ps(acc_u);
#else
    out_g = dot_q8_0_f32_row_inline(g_row, x, nb);
    out_u = dot_q8_0_f32_row_inline(u_row, x, nb);
#endif
}

static inline float e8m0_to_fp32_half_fast(uint8_t x) {
    uint32_t bits = (x < 2U) ? (0x00200000U << x) : (static_cast<uint32_t>(x - 1U) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

// Inline single-row MXFP4 dot product (AVX-512F+BW Zen4 -> AVX2+FMA -> scalar).
// Zero cross-TU call overhead, L1 prefetching, exact E2M1/E8M0 match.
static inline float dot_mxfp4_f32_row_inline(const BlockMXFP4* row, const float* x, size_t nb) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    size_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (b + 6 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(row + b + 6), _MM_HINT_T0);
        }
        const __m512 sc0 = _mm512_set1_ps(e8m0_to_fp32_half_fast(row[b].e));
        const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
        const __m128i lo0 = _mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask0f));
        const __m128i hi0 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f));
        const float* xp0 = x + b * 32;
        __m512 d0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo0)), _mm512_loadu_ps(xp0));
        d0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi0)), _mm512_loadu_ps(xp0 + 16), d0);
        acc0 = _mm512_fmadd_ps(sc0, d0, acc0);

        const __m512 sc1 = _mm512_set1_ps(e8m0_to_fp32_half_fast(row[b + 1].e));
        const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 1].qs));
        const __m128i lo1 = _mm_shuffle_epi8(lut, _mm_and_si128(raw1, mask0f));
        const __m128i hi1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f));
        const float* xp1 = xp0 + 32;
        __m512 d1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo1)), _mm512_loadu_ps(xp1));
        d1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi1)), _mm512_loadu_ps(xp1 + 16), d1);
        acc1 = _mm512_fmadd_ps(sc1, d1, acc1);
    }
    for (; b < nb; ++b) {
        const __m512 sc = _mm512_set1_ps(e8m0_to_fp32_half_fast(row[b].e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask0f));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
        const float* xp = x + b * 32;
        __m512 d = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), _mm512_loadu_ps(xp));
        d = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), _mm512_loadu_ps(xp + 16), d);
        acc0 = _mm512_fmadd_ps(sc, d, acc0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif defined(NEXUS_HAVE_AVX2)
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < nb; ++b) {
        const __m256 sc = _mm256_set1_ps(e8m0_to_fp32_half_fast(row[b].e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask0f));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
        const float* xp = x + b * 32;
        __m256 d = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xp));
        d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(xp + 8), d);
        d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xp + 16), d);
        d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(xp + 24), d);
        acc = _mm256_fmadd_ps(sc, d, acc);
    }
    alignas(32) float a[8];
    _mm256_store_ps(a, acc);
    return (a[0] + a[1]) + (a[2] + a[3]) + (a[4] + a[5]) + (a[6] + a[7]);
#else
    float out = 0.0f;
    QuantizationKernel::fused_gemv_mxfp4(row, x, &out, 1, nb * 32);
    return out;
#endif
}

// Fused gate+up MXFP4 dot product: loads input vector x ONCE for both rows!
static inline void dot_mxfp4_gate_up_row_inline(
    const BlockMXFP4* g_row,
    const BlockMXFP4* u_row,
    const float* x,
    size_t nb,
    float& out_g,
    float& out_u
) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m512 acc_g = _mm512_setzero_ps();
    __m512 acc_u = _mm512_setzero_ps();
    for (size_t b = 0; b < nb; ++b) {
        if (b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(g_row + b + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(u_row + b + 4), _MM_HINT_T0);
        }
        const float* xp = x + b * 32;
        const __m512 x0 = _mm512_loadu_ps(xp);
        const __m512 x1 = _mm512_loadu_ps(xp + 16);

        const __m512 sc_g = _mm512_set1_ps(e8m0_to_fp32_half_fast(g_row[b].e));
        const __m128i raw_g = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_row[b].qs));
        const __m128i lo_g = _mm_shuffle_epi8(lut, _mm_and_si128(raw_g, mask0f));
        const __m128i hi_g = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw_g, 4), mask0f));
        __m512 dg = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_g)), x0);
        dg = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_g)), x1, dg);
        acc_g = _mm512_fmadd_ps(sc_g, dg, acc_g);

        const __m512 sc_u = _mm512_set1_ps(e8m0_to_fp32_half_fast(u_row[b].e));
        const __m128i raw_u = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_row[b].qs));
        const __m128i lo_u = _mm_shuffle_epi8(lut, _mm_and_si128(raw_u, mask0f));
        const __m128i hi_u = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw_u, 4), mask0f));
        __m512 du = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_u)), x0);
        du = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_u)), x1, du);
        acc_u = _mm512_fmadd_ps(sc_u, du, acc_u);
    }
    out_g = _mm512_reduce_add_ps(acc_g);
    out_u = _mm512_reduce_add_ps(acc_u);
#elif defined(NEXUS_HAVE_AVX2)
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 acc_g = _mm256_setzero_ps();
    __m256 acc_u = _mm256_setzero_ps();
    for (size_t b = 0; b < nb; ++b) {
        const float* xp = x + b * 32;
        const __m256 x0 = _mm256_loadu_ps(xp);
        const __m256 x1 = _mm256_loadu_ps(xp + 8);
        const __m256 x2 = _mm256_loadu_ps(xp + 16);
        const __m256 x3 = _mm256_loadu_ps(xp + 24);

        const __m256 sc_g = _mm256_set1_ps(e8m0_to_fp32_half_fast(g_row[b].e));
        const __m128i raw_g = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_row[b].qs));
        const __m128i lo_g = _mm_shuffle_epi8(lut, _mm_and_si128(raw_g, mask0f));
        const __m128i hi_g = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw_g, 4), mask0f));
        __m256 dg = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_g)), x0);
        dg = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_g, 8))), x1, dg);
        dg = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_g)), x2, dg);
        dg = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_g, 8))), x3, dg);
        acc_g = _mm256_fmadd_ps(sc_g, dg, acc_g);

        const __m256 sc_u = _mm256_set1_ps(e8m0_to_fp32_half_fast(u_row[b].e));
        const __m128i raw_u = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_row[b].qs));
        const __m128i lo_u = _mm_shuffle_epi8(lut, _mm_and_si128(raw_u, mask0f));
        const __m128i hi_u = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw_u, 4), mask0f));
        __m256 du = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_u)), x0);
        du = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_u, 8))), x1, du);
        du = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_u)), x2, du);
        du = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_u, 8))), x3, du);
        acc_u = _mm256_fmadd_ps(sc_u, du, acc_u);
    }
    alignas(32) float ag[8], au[8];
    _mm256_store_ps(ag, acc_g);
    _mm256_store_ps(au, acc_u);
    out_g = (ag[0] + ag[1]) + (ag[2] + ag[3]) + (ag[4] + ag[5]) + (ag[6] + ag[7]);
    out_u = (au[0] + au[1]) + (au[2] + au[3]) + (au[4] + au[5]) + (au[6] + au[7]);
#else
    out_g = dot_mxfp4_f32_row_inline(g_row, x, nb);
    out_u = dot_mxfp4_f32_row_inline(u_row, x, nb);
#endif
}

static std::string find_ptx_file() {
    namespace fs = std::filesystem;
    std::vector<std::string> cands;
    std::string mdir = current_module_dir();
    if (!mdir.empty()) {
        cands.push_back(mdir + "/nexus_cuda_kernels.ptx");
        cands.push_back(mdir + "/build/nexus_cuda_kernels.ptx");
        cands.push_back(mdir + "/../build/nexus_cuda_kernels.ptx");
        cands.push_back(mdir + "/../../build/nexus_cuda_kernels.ptx");
    }
    cands.push_back("build/nexus_cuda_kernels.ptx");
    cands.push_back("nexus_cuda_kernels.ptx");
    cands.push_back("python/nexus_llm/nexus_cuda_kernels.ptx");
    cands.push_back("kernels/cuda/nexus_cuda_kernels.ptx");

    for (const auto& c : cands) {
        std::error_code ec;
        if (fs::exists(c, ec) && fs::is_regular_file(c, ec)) {
            std::ifstream f(c, std::ios::binary);
            if (f.is_open()) {
                return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            }
        }
    }
    return "";
}

} // namespace

// ============================================================================
// Dynamic CUDA Driver API Context (zero cudart / nvcc runtime dependency)
// ============================================================================

struct Qwen35MoeEngine::CudaCtx {
    CudaLibHandle lib = nullptr;
    void* ctx = nullptr;
    void* module = nullptr;
    void* stream = nullptr;

    using FnCuInit = int(*)(unsigned int);
    using FnCuDeviceGet = int(*)(int*, int);
    using FnCuCtxCreate = int(*)(void**, unsigned int, int);
    using FnCuCtxDestroy = int(*)(void*);
    using FnCuCtxSetCurrent = int(*)(void*);
    using FnCuModuleLoadData = int(*)(void**, const void*);
    using FnCuModuleUnload = int(*)(void*);
    using FnCuModuleGetFunction = int(*)(void**, void*, const char*);
    using FnCuMemAlloc = int(*)(uint64_t*, size_t);
    using FnCuMemFree = int(*)(uint64_t);
    using FnCuMemHostAlloc = int(*)(void**, size_t, unsigned int);
    using FnCuMemFreeHost = int(*)(void*);
    using FnCuMemHostRegister = int(*)(void*, size_t, unsigned int);
    using FnCuMemHostUnregister = int(*)(void*);
    using FnCuMemsetD8 = int(*)(uint64_t, unsigned char, size_t);
    using FnCuMemGetInfo = int(*)(size_t*, size_t*);
    using FnCuMemcpyHtoD = int(*)(uint64_t, const void*, size_t);
    using FnCuMemcpyDtoH = int(*)(void*, uint64_t, size_t);
    using FnCuMemcpyHtoDAsync = int(*)(uint64_t, const void*, size_t, void*);
    using FnCuMemcpyDtoHAsync = int(*)(void*, uint64_t, size_t, void*);
    using FnCuMemcpyDtoDAsync = int(*)(uint64_t, uint64_t, size_t, void*);
    using FnCuStreamCreate = int(*)(void**, unsigned int);
    using FnCuStreamDestroy = int(*)(void*);
    using FnCuStreamSynchronize = int(*)(void*);
    using FnCuStreamWaitEvent = int(*)(void*, void*, unsigned int);
    using FnCuEventCreate = int(*)(void**, unsigned int);
    using FnCuEventDestroy = int(*)(void*);
    using FnCuEventRecord = int(*)(void*, void*);
    using FnCuStreamBeginCapture = int(*)(void*, int);
    using FnCuStreamEndCapture = int(*)(void*, void**);
    using FnCuGraphInstantiate = int(*)(void**, void*, unsigned long long);
    using FnCuGraphLaunch = int(*)(void*, void*);
    using FnCuGraphDestroy = int(*)(void*);
    using FnCuGraphExecDestroy = int(*)(void*);
    using FnCuLaunchKernel = int(*)(
        void*, unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, void*, void**, void**
    );

    FnCuInit f_cuInit = nullptr;
    FnCuDeviceGet f_cuDeviceGet = nullptr;
    FnCuCtxCreate f_cuCtxCreate = nullptr;
    FnCuCtxDestroy f_cuCtxDestroy = nullptr;
    FnCuCtxSetCurrent f_cuCtxSetCurrent = nullptr;
    FnCuModuleLoadData f_cuModuleLoadData = nullptr;
    FnCuModuleUnload f_cuModuleUnload = nullptr;
    FnCuModuleGetFunction f_cuModuleGetFunction = nullptr;
    FnCuMemAlloc f_cuMemAlloc = nullptr;
    FnCuMemFree f_cuMemFree = nullptr;
    FnCuMemHostAlloc f_cuMemHostAlloc = nullptr;
    FnCuMemFreeHost f_cuMemFreeHost = nullptr;
    FnCuMemHostRegister f_cuMemHostRegister = nullptr;
    FnCuMemHostUnregister f_cuMemHostUnregister = nullptr;
    FnCuMemsetD8 f_cuMemsetD8 = nullptr;
    FnCuMemGetInfo f_cuMemGetInfo = nullptr;
    FnCuMemcpyHtoD f_cuMemcpyHtoD = nullptr;
    FnCuMemcpyDtoH f_cuMemcpyDtoH = nullptr;
    FnCuMemcpyHtoDAsync f_cuMemcpyHtoDAsync = nullptr;
    FnCuMemcpyDtoHAsync f_cuMemcpyDtoHAsync = nullptr;
    FnCuMemcpyDtoDAsync f_cuMemcpyDtoDAsync = nullptr;
    FnCuStreamCreate f_cuStreamCreate = nullptr;
    FnCuStreamDestroy f_cuStreamDestroy = nullptr;
    FnCuStreamSynchronize f_cuStreamSynchronize = nullptr;
    FnCuStreamWaitEvent f_cuStreamWaitEvent = nullptr;
    FnCuEventCreate f_cuEventCreate = nullptr;
    FnCuEventDestroy f_cuEventDestroy = nullptr;
    FnCuEventRecord f_cuEventRecord = nullptr;
    void* copy_stream = nullptr;
    void* ev_copy_done = nullptr;
    std::vector<void*> registered_host_ptrs;
    FnCuStreamBeginCapture f_cuStreamBeginCapture = nullptr;
    FnCuStreamEndCapture f_cuStreamEndCapture = nullptr;
    FnCuGraphInstantiate f_cuGraphInstantiate = nullptr;
    FnCuGraphLaunch f_cuGraphLaunch = nullptr;
    FnCuGraphDestroy f_cuGraphDestroy = nullptr;
    FnCuGraphExecDestroy f_cuGraphExecDestroy = nullptr;
    FnCuLaunchKernel f_cuLaunchKernel = nullptr;

    // 18 PTX kernel handles
    void* fn_quant_q8_1 = nullptr;
    void* fn_q8_gemv = nullptr;
    void* fn_f32_gemv = nullptr;
    void* fn_rmsnorm = nullptr;
    void* fn_rmsnorm_quant = nullptr;
    void* fn_gdn_conv = nullptr;
    void* fn_gdn_l2norm = nullptr;
    void* fn_gdn_step = nullptr;
    void* fn_gqa_qknorm_rope = nullptr;
    void* fn_gqa_attn = nullptr;
    void* fn_moe_router = nullptr;
    void* fn_swiglu = nullptr;
    void* fn_sh_gate_add = nullptr;
    void* fn_mxfp4_gate_up = nullptr;
    void* fn_mxfp4_down = nullptr;
    void* fn_argmax1 = nullptr;
    void* fn_argmax2 = nullptr;
    void* fn_vec_add = nullptr;

    // Device allocations tracked for RAII release
    std::vector<uint64_t> owned_allocs;

    // Device model head + activation scratch pointers
    uint64_t d_output_w = 0;
    uint64_t d_output_norm = 0;

    uint64_t d_x = 0;
    uint64_t d_norm = 0;
    uint64_t d_x_q8 = 0;
    uint64_t d_qkv_mixed = 0;
    uint64_t d_qkv_conv = 0;
    uint64_t d_q_norm = 0;
    uint64_t d_k_norm = 0;
    uint64_t d_z_gate = 0;
    uint64_t d_beta_raw = 0;
    uint64_t d_alpha_raw = 0;
    uint64_t d_attn_pre = 0;
    uint64_t d_attn_pre_q8 = 0;
    uint64_t d_attn_out = 0;

    uint64_t d_gqa_q_full = 0;
    uint64_t d_gqa_k = 0;
    uint64_t d_gqa_v = 0;
    uint64_t d_gqa_q_normed = 0;
    uint64_t d_gqa_gate = 0;

    uint64_t d_ffn_res = 0;
    uint64_t d_post_norm = 0;
    uint64_t d_sh_g = 0;
    uint64_t d_sh_u = 0;
    uint64_t d_sh_swi = 0;
    uint64_t d_sh_swi_q8 = 0;
    uint64_t d_sh_out = 0;
    uint64_t d_router_logits = 0;
    uint64_t d_topk_ids = 0;
    uint64_t d_topk_w = 0;
    uint64_t d_exp_swi = 0;
    uint64_t d_exp_swi_q8 = 0;
    uint64_t d_moe_cpu_out = 0;

    uint64_t d_logits = 0;
    uint64_t d_argmax_vals = 0;
    uint64_t d_argmax_ids = 0;
    uint64_t d_out_token = 0;
    uint64_t d_pos_seq = 0; // [pos, seq_len] for graph-capturable GQA kernels

    // ExpertFlow hot-expert VRAM cache slab + per-token hit-slot buffers
    uint64_t d_exp_cache_gate = 0;
    uint64_t d_exp_cache_up = 0;
    uint64_t d_exp_cache_down = 0;
    uint64_t d_hit_slots = 0;
    uint64_t d_hit_w = 0;

    // Pinned host staging buffers for zero-copy WDDM DMA transfers
    std::vector<void*> pinned_allocs;
    float* p_x_in = nullptr;
    uint32_t* p_pos_seq = nullptr;
    float* p_post_norm = nullptr;
    uint32_t* p_topk_ids = nullptr;
    float* p_topk_w = nullptr;
    uint32_t* p_hit_slots = nullptr;
    float* p_hit_w = nullptr;
    float* p_moe_out = nullptr;
    uint32_t* p_out_tok = nullptr;
    // Pinned async DMA bounce staging buffers for non-blocking expert streaming
    static constexpr size_t DMA_STAGE_SLOTS = 32;
    uint8_t* p_dma_gate = nullptr;
    uint8_t* p_dma_up = nullptr;
    uint8_t* p_dma_down = nullptr;

    // CUDA Graph execs (collapse ~550 WDDM kernel launches into 1 launch!)
    bool graphs_ready = false;
    bool graphs_attempted = false;
    uint32_t prefix_gpu_layers = 0;
    uint64_t d_prefix_out_x = 0;
    void* graph_prefix = nullptr;
    void* graph_lm_head = nullptr;
    std::vector<void*> graph_ovf_pre;
    std::vector<void*> graph_ovf_shexp;

    template <typename T>
    T* alloc_pinned(size_t count) {
        if (!f_cuMemHostAlloc || count == 0) return nullptr;
        void* p = nullptr;
        if (f_cuMemHostAlloc(&p, count * sizeof(T), 0U) != 0 || !p) return nullptr;
        pinned_allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void destroy_graphs() {
        if (f_cuGraphExecDestroy) {
            if (graph_prefix) { f_cuGraphExecDestroy(graph_prefix); graph_prefix = nullptr; }
            if (graph_lm_head) { f_cuGraphExecDestroy(graph_lm_head); graph_lm_head = nullptr; }
            for (void*& g : graph_ovf_pre) {
                if (g) { f_cuGraphExecDestroy(g); g = nullptr; }
            }
            for (void*& g : graph_ovf_shexp) {
                if (g) { f_cuGraphExecDestroy(g); g = nullptr; }
            }
        }
        graph_ovf_pre.clear();
        graph_ovf_shexp.clear();
        graphs_ready = false;
    }

    template <typename Fn>
    void* capture_one(Fn&& body) {
        if (!f_cuStreamBeginCapture || !f_cuStreamEndCapture || !f_cuGraphInstantiate || !f_cuGraphDestroy) {
            return nullptr;
        }
        if (f_cuStreamBeginCapture(stream, 0) != 0) return nullptr;
        body();
        void* g = nullptr;
        if (f_cuStreamEndCapture(stream, &g) != 0 || !g) return nullptr;
        void* ge = nullptr;
        int rc = f_cuGraphInstantiate(&ge, g, 0ULL);
        f_cuGraphDestroy(g);
        if (rc != 0 || !ge) return nullptr;
        return ge;
    }

    uint64_t alloc(size_t bytes) {
        if (bytes == 0 || !f_cuMemAlloc) return 0;
        uint64_t ptr = 0;
        if (f_cuMemAlloc(&ptr, bytes) != 0 || ptr == 0) return 0;
        owned_allocs.push_back(ptr);
        return ptr;
    }

    // Bump-arena sub-allocator: packs ~450 small non-expert tensors + states into 2 allocations
    // (eliminates WDDM 2 MiB per-allocation rounding waste so extra MoE layers fit in VRAM!)
    uint64_t arena_base = 0;
    size_t arena_cap = 0;
    size_t arena_off = 0;

    bool init_arena(size_t bytes) {
        size_t aligned = (bytes + 255ULL) & ~255ULL;
        uint64_t p = alloc(aligned);
        if (!p) return false;
        arena_base = p;
        arena_cap = aligned;
        arena_off = 0;
        return true;
    }

    uint64_t arena_alloc(size_t bytes) {
        size_t aligned = (bytes + 255ULL) & ~255ULL;
        if (arena_base && arena_off + aligned <= arena_cap) {
            uint64_t p = arena_base + arena_off;
            arena_off += aligned;
            return p;
        }
        return alloc(aligned);
    }

    bool upload_arena(uint64_t& dst, const void* src, size_t bytes) {
        if (!src || bytes == 0) return false;
        uint64_t p = arena_alloc(bytes);
        if (!p) return false;
        if (f_cuMemcpyHtoD(p, src, bytes) != 0) return false;
        dst = p;
        return true;
    }

    void launch(void* fn, unsigned int gx, unsigned int gy, unsigned int bx, unsigned int by, void** params) {
        if (f_cuLaunchKernel(fn, gx, gy, 1, bx, by, 1, 0, stream, params, nullptr) != 0) {
            // Keep fast path silent unless checked
        }
    }
};

// ============================================================================
// Qwen35MoeEngine Lifecycle
// ============================================================================

bool Qwen35MoeEngine::is_qwen35_moe_model(MemoryTierManager& tier_mgr, const ModelMetadata& metadata) {
    if (metadata.architecture == "qwen35moe") return true;
    return tier_mgr.get_tensor_view("blk.0.ssm_conv1d.weight") != nullptr &&
           tier_mgr.get_tensor_view("blk.0.ffn_gate_exps.weight") != nullptr;
}

Qwen35MoeEngine::Qwen35MoeEngine(
    std::shared_ptr<MemoryTierManager> tier_mgr,
    const ModelMetadata& metadata,
    size_t max_ctx,
    size_t vram_reserve_mb,
    bool force_cpu,
    size_t vram_budget_mb
) : tier_mgr_(std::move(tier_mgr)),
    max_ctx_(std::max<size_t>(64, max_ctx)),
    vram_reserve_mb_(vram_reserve_mb),
    vram_budget_mb_(vram_budget_mb) {
    if (vram_budget_mb_ == 0) {
        if (const char* env_b = std::getenv("NEXUS_VRAM_BUDGET_MB")) {
            size_t b = static_cast<size_t>(std::strtoull(env_b, nullptr, 10));
            if (b > 0) vram_budget_mb_ = b;
        }
    }
    auto t0 = std::chrono::high_resolution_clock::now();

    if (!tier_mgr_) {
        error_msg_ = "Null MemoryTierManager";
        return;
    }
    if (!parse_config(metadata) || !bind_host_weights()) {
        return;
    }

    const size_t conv_dim = static_cast<size_t>(cfg_.ssm_k_heads) * cfg_.ssm_state_size * 2U + cfg_.ssm_inner_size;
    h_x_.assign(cfg_.hidden_dim, 0.0f);
    h_post_norm_.assign(cfg_.hidden_dim, 0.0f);
    h_moe_out_.assign(cfg_.hidden_dim, 0.0f);
    h_topk_ids_.assign(cfg_.top_k, 0U);
    h_topk_w_.assign(cfg_.top_k, 0.0f);
    h_expert_swi_.assign(cfg_.moe_intermediate, 0.0f);
    h_swi_all_.assign(static_cast<size_t>(cfg_.top_k) * cfg_.moe_intermediate, 0.0f);
    h_expert_down_.assign(cfg_.hidden_dim, 0.0f);
    last_logits_.assign(cfg_.vocab_size, 0.0f);

    // Preallocate zero-alloc CPU tier scratch buffers
    const size_t val_dim_sz = cfg_.ssm_inner_size;
    const size_t q_dim_sz = static_cast<size_t>(cfg_.attn_heads) * cfg_.attn_head_dim;
    const size_t kv_dim_sz = static_cast<size_t>(cfg_.attn_kv_heads) * cfg_.attn_head_dim;
    h_cpu_norm_.assign(cfg_.hidden_dim, 0.0f);
    h_cpu_attn_out_.assign(cfg_.hidden_dim, 0.0f);
    h_cpu_ffn_res_.assign(cfg_.hidden_dim, 0.0f);
    h_cpu_qkv_.assign(conv_dim, 0.0f);
    h_cpu_qkv_conv_.assign(conv_dim, 0.0f);
    h_cpu_z_gate_.assign(val_dim_sz, 0.0f);
    h_cpu_beta_.assign(cfg_.ssm_v_heads, 0.0f);
    h_cpu_alpha_.assign(cfg_.ssm_v_heads, 0.0f);
    h_cpu_qn_.assign(static_cast<size_t>(cfg_.ssm_k_heads) * cfg_.ssm_state_size, 0.0f);
    h_cpu_kn_.assign(static_cast<size_t>(cfg_.ssm_k_heads) * cfg_.ssm_state_size, 0.0f);
    h_cpu_ssm_out_.assign(val_dim_sz, 0.0f);
    h_cpu_gqa_q_full_.assign(q_dim_sz * 2U, 0.0f);
    h_cpu_gqa_k_.assign(kv_dim_sz, 0.0f);
    h_cpu_gqa_v_.assign(kv_dim_sz, 0.0f);
    h_cpu_gqa_qn_.assign(q_dim_sz, 0.0f);
    h_cpu_gqa_gate_.assign(q_dim_sz, 0.0f);
    h_cpu_gqa_pre_.assign(q_dim_sz, 0.0f);
    h_cpu_sh_swi_.assign(cfg_.shared_intermediate, 0.0f);
    h_cpu_sh_out_.assign(cfg_.hidden_dim, 0.0f);
    h_cpu_r_logits_.assign(cfg_.num_experts, 0.0f);
    h_cpu_probs_.assign(cfg_.num_experts, 0.0f);

    gate_exp_stride_bytes_ = static_cast<uint64_t>(cfg_.moe_intermediate) * (cfg_.hidden_dim / 32U) * 17ULL;
    down_exp_stride_bytes_ = static_cast<uint64_t>(cfg_.hidden_dim) * (cfg_.moe_intermediate / 32U) * 17ULL;

    start_worker_pool();

    if (!force_cpu && init_cuda_and_upload()) {
        cuda_active_ = true;
        const char* simd_sfx =
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
            "AVX512";
#else
            "AVX2";
#endif
        if (saee_active_) {
            backend_name_ = std::string("CUDA-SM89-SAEE+") + simd_sfx + "-Tier0";
        } else {
            backend_name_ = (cpu_overflow_moe_layers_ == 0)
                ? "CUDA-SM89-PTX-FullVRAM"
                : (std::string("CUDA-SM89-PTX+") + simd_sfx + "-Hybrid");
        }
    } else {
        release_cuda();
        cuda_active_ = false;
        backend_name_ = "CPU-AVX2";
        gpu_moe_layers_ = 0;
        cpu_overflow_moe_layers_ = cfg_.num_layers;

        cpu_conv_hist_.assign(cfg_.num_layers, {});
        cpu_ssm_state_.assign(cfg_.num_layers, {});
        cpu_k_cache_.assign(cfg_.num_layers, {});
        cpu_v_cache_.assign(cfg_.num_layers, {});
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            if (host_layers_[l].is_recurrent) {
                cpu_conv_hist_[l].assign(conv_dim * 3U, 0.0f);
                cpu_ssm_state_[l].assign(static_cast<size_t>(cfg_.ssm_v_heads) * cfg_.ssm_state_size * (cfg_.ssm_inner_size / cfg_.ssm_v_heads), 0.0f);
            } else {
                cpu_k_cache_[l].assign(static_cast<size_t>(cfg_.attn_kv_heads) * max_ctx_ * cfg_.attn_head_dim, 0.0f);
                cpu_v_cache_[l].assign(static_cast<size_t>(cfg_.attn_kv_heads) * max_ctx_ * cfg_.attn_head_dim, 0.0f);
            }
        }
    }

    reset_state();
    valid_ = true;
    auto t1 = std::chrono::high_resolution_clock::now();
    load_time_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();

    double vram_red = 0.0;
    if (model_total_bytes_ > 0 && (vram_weights_bytes_ + vram_state_bytes_) < model_total_bytes_) {
        vram_red = 100.0 * (1.0 - static_cast<double>(vram_weights_bytes_ + vram_state_bytes_) / static_cast<double>(model_total_bytes_));
    }
    std::cout << "[Qwen35MoeEngine] Ready (" << backend_name_
              << "): layers=" << cfg_.num_layers
              << ", gpu_moe=" << gpu_moe_layers_
              << ", cpu_overflow_moe=" << cpu_overflow_moe_layers_
              << ", streamed_nonexp=" << streamed_nonexp_layers_
              << ", vram_weights=" << (vram_weights_bytes_ / (1024 * 1024)) << " MiB"
              << ", vram_state=" << (vram_state_bytes_ / (1024 * 1024)) << " MiB"
              << ", vram_saved=" << vram_red << "%"
              << ", load=" << load_time_ms_ << " ms" << std::endl;
}

Qwen35MoeEngine::~Qwen35MoeEngine() {
    release_cuda();
    stop_worker_pool();
}

bool Qwen35MoeEngine::parse_config(const ModelMetadata& metadata) {
    const std::string pfx = metadata.architecture.empty() ? "qwen35moe" : metadata.architecture;
    cfg_.vocab_size = metadata.vocab_size > 0 ? metadata.vocab_size : 248320U;
    cfg_.num_layers = read_attr_u32(metadata, pfx + ".block_count", metadata.num_hidden_layers > 0 ? metadata.num_hidden_layers : 40U);
    cfg_.hidden_dim = read_attr_u32(metadata, pfx + ".embedding_length", metadata.hidden_size > 0 ? metadata.hidden_size : 2048U);
    cfg_.num_experts = read_attr_u32(metadata, pfx + ".expert_count", metadata.num_experts > 0 ? metadata.num_experts : 90U);
    cfg_.top_k = read_attr_u32(metadata, pfx + ".expert_used_count", metadata.num_experts_per_tok > 0 ? metadata.num_experts_per_tok : 8U);
    cfg_.moe_intermediate = read_attr_u32(metadata, pfx + ".expert_feed_forward_length", 512U);
    cfg_.shared_intermediate = read_attr_u32(metadata, pfx + ".expert_shared_feed_forward_length", cfg_.moe_intermediate);
    cfg_.full_attention_interval = read_attr_u32(metadata, pfx + ".full_attention_interval", 4U);
    cfg_.attn_heads = read_attr_u32(metadata, pfx + ".attention.head_count", metadata.num_attention_heads > 0 ? metadata.num_attention_heads : 16U);
    cfg_.attn_kv_heads = read_attr_u32(metadata, pfx + ".attention.head_count_kv", metadata.num_key_value_heads > 0 ? metadata.num_key_value_heads : 2U);
    cfg_.attn_head_dim = read_attr_u32(metadata, pfx + ".attention.key_length", metadata.head_dim > 0 ? metadata.head_dim : 256U);
    cfg_.rope_dim = read_attr_u32(metadata, pfx + ".rope.dimension_count", 64U);
    cfg_.rope_freq_base = read_attr_f32(metadata, pfx + ".rope.freq_base", metadata.rope_theta > 0.0f ? metadata.rope_theta : 10000000.0f);
    cfg_.rms_eps = read_attr_f32(metadata, pfx + ".attention.layer_norm_rms_epsilon", metadata.rms_norm_eps > 0.0f ? metadata.rms_norm_eps : 1e-6f);
    cfg_.ssm_conv_kernel = read_attr_u32(metadata, pfx + ".ssm.conv_kernel", 4U);
    cfg_.ssm_inner_size = read_attr_u32(metadata, pfx + ".ssm.inner_size", 4096U);
    cfg_.ssm_state_size = read_attr_u32(metadata, pfx + ".ssm.state_size", 128U);
    cfg_.ssm_k_heads = read_attr_u32(metadata, pfx + ".ssm.group_count", 16U);
    cfg_.ssm_v_heads = read_attr_u32(metadata, pfx + ".ssm.time_step_rank", 32U);

    if (cfg_.hidden_dim % 32U != 0 || cfg_.moe_intermediate % 32U != 0 || cfg_.ssm_conv_kernel != 4U ||
        cfg_.attn_head_dim > 256U || cfg_.ssm_state_size > 128U || cfg_.num_experts > 256U || cfg_.top_k > 32U) {
        error_msg_ = "Unsupported Qwen35Moe geometry for optimized PTX kernels";
        return false;
    }
    return true;
}

bool Qwen35MoeEngine::bind_host_weights() {
    auto get_tv = [&](const std::string& name) -> TensorView* {
        return tier_mgr_->get_tensor_view(name);
    };

    TensorView* tv_emb = get_tv("token_embd.weight");
    TensorView* tv_out = get_tv("output.weight");
    TensorView* tv_onorm = get_tv("output_norm.weight");
    if (!tv_emb || !tv_emb->host_ptr || !tv_out || !tv_out->host_ptr || !tv_onorm || !tv_onorm->host_ptr) {
        error_msg_ = "Missing token_embd.weight, output.weight, or output_norm.weight";
        return false;
    }
    host_token_embd_ = tv_emb->host_ptr;
    dt_token_embd_ = tv_emb->dtype;
    host_output_w_ = tv_out->host_ptr;
    dt_output_w_ = tv_out->dtype;
    host_output_norm_ = static_cast<const float*>(tv_onorm->host_ptr);

    if (tv_emb->shape.dims.size() >= 2 && tv_emb->shape.dims[1] > 0) {
        cfg_.vocab_size = static_cast<uint32_t>(tv_emb->shape.dims[1]);
    }
    model_total_bytes_ = tv_emb->byte_size + tv_out->byte_size + tv_onorm->byte_size;

    host_layers_.resize(cfg_.num_layers);
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        HostLayerWeights& lw = host_layers_[l];
        std::string pfx = "blk." + std::to_string(l) + ".";
        lw.is_recurrent = (((l + 1U) % cfg_.full_attention_interval) != 0U);

        auto req = [&](const std::string& sfx) -> TensorView* {
            auto* tv = get_tv(pfx + sfx);
            if (tv) model_total_bytes_ += tv->byte_size;
            return tv;
        };

        auto* an = req("attn_norm.weight");
        auto* pn = req("post_attention_norm.weight");
        auto* ri = req("ffn_gate_inp.weight");
        auto* si = req("ffn_gate_inp_shexp.weight");
        auto* sg = req("ffn_gate_shexp.weight");
        auto* su = req("ffn_up_shexp.weight");
        auto* sd = req("ffn_down_shexp.weight");
        auto* eg = req("ffn_gate_exps.weight");
        auto* eu = req("ffn_up_exps.weight");
        auto* ed = req("ffn_down_exps.weight");
        if (!an || !pn || !ri || !si || !sg || !su || !sd || !eg || !eu || !ed) {
            error_msg_ = "Missing FFN/norm tensor in layer " + std::to_string(l);
            return false;
        }
        lw.attn_norm = static_cast<const float*>(an->host_ptr);
        lw.post_attn_norm = static_cast<const float*>(pn->host_ptr);
        lw.ffn_gate_inp = static_cast<const float*>(ri->host_ptr);
        lw.ffn_gate_inp_shexp = static_cast<const float*>(si->host_ptr);
        lw.ffn_gate_shexp = sg->host_ptr; lw.dt_sh_g = sg->dtype;
        lw.ffn_up_shexp = su->host_ptr;   lw.dt_sh_u = su->dtype;
        lw.ffn_down_shexp = sd->host_ptr; lw.dt_sh_d = sd->dtype;
        lw.ffn_gate_exps = static_cast<const uint8_t*>(eg->host_ptr);
        lw.ffn_up_exps = static_cast<const uint8_t*>(eu->host_ptr);
        lw.ffn_down_exps = static_cast<const uint8_t*>(ed->host_ptr);
        lw.dt_exps = eg->dtype;

        if (lw.is_recurrent) {
            auto* qkv = req("attn_qkv.weight");
            auto* gate = req("attn_gate.weight");
            auto* alpha = req("ssm_alpha.weight");
            auto* beta = req("ssm_beta.weight");
            auto* conv = req("ssm_conv1d.weight");
            auto* sa = req("ssm_a");
            auto* dtb = req("ssm_dt.bias");
            auto* sn = req("ssm_norm.weight");
            auto* so = req("ssm_out.weight");
            if (!qkv || !gate || !alpha || !beta || !conv || !sa || !dtb || !sn || !so) {
                error_msg_ = "Missing Gated DeltaNet tensor in layer " + std::to_string(l);
                return false;
            }
            lw.attn_qkv = qkv->host_ptr;   lw.dt_qkv = qkv->dtype;
            lw.attn_gate = gate->host_ptr; lw.dt_gate = gate->dtype;
            lw.ssm_alpha = alpha->host_ptr; lw.dt_alpha = alpha->dtype;
            lw.ssm_beta = beta->host_ptr;  lw.dt_beta = beta->dtype;
            lw.ssm_conv1d = static_cast<const float*>(conv->host_ptr);
            lw.ssm_a = static_cast<const float*>(sa->host_ptr);
            lw.ssm_dt_bias = static_cast<const float*>(dtb->host_ptr);
            lw.ssm_norm = static_cast<const float*>(sn->host_ptr);
            lw.ssm_out = so->host_ptr;     lw.dt_ssm_out = so->dtype;
        } else {
            auto* q = req("attn_q.weight");
            auto* k = req("attn_k.weight");
            auto* v = req("attn_v.weight");
            auto* qn = req("attn_q_norm.weight");
            auto* kn = req("attn_k_norm.weight");
            auto* ao = req("attn_output.weight");
            if (!q || !k || !v || !qn || !kn || !ao) {
                error_msg_ = "Missing GQA tensor in layer " + std::to_string(l);
                return false;
            }
            lw.attn_q = q->host_ptr;      lw.dt_q = q->dtype;
            lw.attn_k = k->host_ptr;      lw.dt_k = k->dtype;
            lw.attn_v = v->host_ptr;      lw.dt_v = v->dtype;
            lw.attn_q_norm = static_cast<const float*>(qn->host_ptr);
            lw.attn_k_norm = static_cast<const float*>(kn->host_ptr);
            lw.attn_output = ao->host_ptr; lw.dt_attn_out = ao->dtype;
        }
    }
    return true;
}

bool Qwen35MoeEngine::init_cuda_and_upload() {
    if (dt_output_w_ != DataType::GGUF_Q8_0) return false;
    for (const auto& lw : host_layers_) {
        if (lw.dt_exps != DataType::MXFP4 || lw.dt_sh_g != DataType::GGUF_Q8_0 ||
            lw.dt_sh_u != DataType::GGUF_Q8_0 || lw.dt_sh_d != DataType::GGUF_Q8_0) {
            return false;
        }
    }

    std::string ptx = find_ptx_file();
    if (ptx.empty()) {
        std::cerr << "[Qwen35MoeEngine] nexus_cuda_kernels.ptx not found; using CPU AVX2 fallback." << std::endl;
        return false;
    }

    cuda_ = std::make_unique<CudaCtx>();
#if defined(_WIN32) || defined(_WIN64)
    cuda_->lib = NX_CU_LOAD("nvcuda.dll");
#else
    cuda_->lib = NX_CU_LOAD("libcuda.so.1");
    if (!cuda_->lib) cuda_->lib = NX_CU_LOAD("libcuda.so");
#endif
    if (!cuda_->lib) return false;

    auto sym = [&](const char* a, const char* b = nullptr) -> void* {
        void* p = reinterpret_cast<void*>(NX_CU_SYM(cuda_->lib, a));
        if (!p && b) p = reinterpret_cast<void*>(NX_CU_SYM(cuda_->lib, b));
        return p;
    };

    cuda_->f_cuInit = reinterpret_cast<CudaCtx::FnCuInit>(sym("cuInit"));
    cuda_->f_cuDeviceGet = reinterpret_cast<CudaCtx::FnCuDeviceGet>(sym("cuDeviceGet"));
    cuda_->f_cuCtxCreate = reinterpret_cast<CudaCtx::FnCuCtxCreate>(sym("cuCtxCreate_v2", "cuCtxCreate"));
    cuda_->f_cuCtxDestroy = reinterpret_cast<CudaCtx::FnCuCtxDestroy>(sym("cuCtxDestroy_v2", "cuCtxDestroy"));
    cuda_->f_cuCtxSetCurrent = reinterpret_cast<CudaCtx::FnCuCtxSetCurrent>(sym("cuCtxSetCurrent"));
    cuda_->f_cuModuleLoadData = reinterpret_cast<CudaCtx::FnCuModuleLoadData>(sym("cuModuleLoadData"));
    cuda_->f_cuModuleUnload = reinterpret_cast<CudaCtx::FnCuModuleUnload>(sym("cuModuleUnload"));
    cuda_->f_cuModuleGetFunction = reinterpret_cast<CudaCtx::FnCuModuleGetFunction>(sym("cuModuleGetFunction"));
    cuda_->f_cuMemAlloc = reinterpret_cast<CudaCtx::FnCuMemAlloc>(sym("cuMemAlloc_v2", "cuMemAlloc"));
    cuda_->f_cuMemFree = reinterpret_cast<CudaCtx::FnCuMemFree>(sym("cuMemFree_v2", "cuMemFree"));
    cuda_->f_cuMemHostAlloc = reinterpret_cast<CudaCtx::FnCuMemHostAlloc>(sym("cuMemHostAlloc"));
    cuda_->f_cuMemFreeHost = reinterpret_cast<CudaCtx::FnCuMemFreeHost>(sym("cuMemFreeHost"));
    cuda_->f_cuMemHostRegister = reinterpret_cast<CudaCtx::FnCuMemHostRegister>(sym("cuMemHostRegister_v2", "cuMemHostRegister"));
    cuda_->f_cuMemHostUnregister = reinterpret_cast<CudaCtx::FnCuMemHostUnregister>(sym("cuMemHostUnregister"));
    cuda_->f_cuMemsetD8 = reinterpret_cast<CudaCtx::FnCuMemsetD8>(sym("cuMemsetD8_v2", "cuMemsetD8"));
    cuda_->f_cuMemGetInfo = reinterpret_cast<CudaCtx::FnCuMemGetInfo>(sym("cuMemGetInfo_v2", "cuMemGetInfo"));
    cuda_->f_cuMemcpyHtoD = reinterpret_cast<CudaCtx::FnCuMemcpyHtoD>(sym("cuMemcpyHtoD_v2", "cuMemcpyHtoD"));
    cuda_->f_cuMemcpyDtoH = reinterpret_cast<CudaCtx::FnCuMemcpyDtoH>(sym("cuMemcpyDtoH_v2", "cuMemcpyDtoH"));
    cuda_->f_cuMemcpyHtoDAsync = reinterpret_cast<CudaCtx::FnCuMemcpyHtoDAsync>(sym("cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync"));
    cuda_->f_cuMemcpyDtoHAsync = reinterpret_cast<CudaCtx::FnCuMemcpyDtoHAsync>(sym("cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync"));
    cuda_->f_cuMemcpyDtoDAsync = reinterpret_cast<CudaCtx::FnCuMemcpyDtoDAsync>(sym("cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync"));
    cuda_->f_cuStreamCreate = reinterpret_cast<CudaCtx::FnCuStreamCreate>(sym("cuStreamCreate"));
    cuda_->f_cuStreamDestroy = reinterpret_cast<CudaCtx::FnCuStreamDestroy>(sym("cuStreamDestroy_v2", "cuStreamDestroy"));
    cuda_->f_cuStreamSynchronize = reinterpret_cast<CudaCtx::FnCuStreamSynchronize>(sym("cuStreamSynchronize"));
    cuda_->f_cuStreamWaitEvent = reinterpret_cast<CudaCtx::FnCuStreamWaitEvent>(sym("cuStreamWaitEvent"));
    cuda_->f_cuEventCreate = reinterpret_cast<CudaCtx::FnCuEventCreate>(sym("cuEventCreate"));
    cuda_->f_cuEventDestroy = reinterpret_cast<CudaCtx::FnCuEventDestroy>(sym("cuEventDestroy_v2", "cuEventDestroy"));
    cuda_->f_cuEventRecord = reinterpret_cast<CudaCtx::FnCuEventRecord>(sym("cuEventRecord"));
    cuda_->f_cuStreamBeginCapture = reinterpret_cast<CudaCtx::FnCuStreamBeginCapture>(sym("cuStreamBeginCapture_v2", "cuStreamBeginCapture"));
    cuda_->f_cuStreamEndCapture = reinterpret_cast<CudaCtx::FnCuStreamEndCapture>(sym("cuStreamEndCapture"));
    cuda_->f_cuGraphInstantiate = reinterpret_cast<CudaCtx::FnCuGraphInstantiate>(sym("cuGraphInstantiateWithFlags", "cuGraphInstantiate"));
    cuda_->f_cuGraphLaunch = reinterpret_cast<CudaCtx::FnCuGraphLaunch>(sym("cuGraphLaunch"));
    cuda_->f_cuGraphDestroy = reinterpret_cast<CudaCtx::FnCuGraphDestroy>(sym("cuGraphDestroy"));
    cuda_->f_cuGraphExecDestroy = reinterpret_cast<CudaCtx::FnCuGraphExecDestroy>(sym("cuGraphExecDestroy"));
    cuda_->f_cuLaunchKernel = reinterpret_cast<CudaCtx::FnCuLaunchKernel>(sym("cuLaunchKernel"));

    if (!cuda_->f_cuInit || !cuda_->f_cuDeviceGet || !cuda_->f_cuCtxCreate ||
        !cuda_->f_cuModuleLoadData || !cuda_->f_cuModuleGetFunction ||
        !cuda_->f_cuMemAlloc || !cuda_->f_cuMemcpyHtoD || !cuda_->f_cuMemcpyDtoH ||
        !cuda_->f_cuLaunchKernel || !cuda_->f_cuStreamCreate || !cuda_->f_cuStreamSynchronize) {
        return false;
    }

    if (cuda_->f_cuInit(0) != 0) return false;
    int dev = 0;
    if (cuda_->f_cuDeviceGet(&dev, 0) != 0) return false;
    if (cuda_->f_cuCtxCreate(&cuda_->ctx, 0, dev) != 0) return false;
    if (cuda_->f_cuStreamCreate(&cuda_->stream, 0) != 0) return false;
    if (cuda_->f_cuStreamCreate(&cuda_->copy_stream, 1U /* CU_STREAM_NON_BLOCKING */) == 0 && cuda_->copy_stream) {
        if (cuda_->f_cuEventCreate && cuda_->f_cuEventCreate(&cuda_->ev_copy_done, 2U /* CU_EVENT_DISABLE_TIMING */) == 0) {
            dual_stream_overlap_active_ = true;
        }
    }
#if !defined(_WIN32) && !defined(_WIN64)
    {
        CudaLibHandle hGds = NX_CU_LOAD("libcufile.so.0");
        if (!hGds) hGds = NX_CU_LOAD("libcufile.so");
        if (hGds) {
            gds_available_ = true;
            NX_CU_FREE(hGds);
        }
    }
#endif
    if (cuda_->f_cuModuleLoadData(&cuda_->module, ptx.c_str()) != 0) return false;

    auto get_fn = [&](const char* name, void*& out) -> bool {
        return cuda_->f_cuModuleGetFunction(&out, cuda_->module, name) == 0 && out != nullptr;
    };
    if (!get_fn("quantize_f32_to_q8_1_kernel", cuda_->fn_quant_q8_1) ||
        !get_fn("q8_0_q8_1_gemv_f32_kernel", cuda_->fn_q8_gemv) ||
        !get_fn("f32_gemv_f32_kernel", cuda_->fn_f32_gemv) ||
        !get_fn("rmsnorm_f32_kernel", cuda_->fn_rmsnorm) ||
        !get_fn("rmsnorm_quant_q8_1_f32_kernel", cuda_->fn_rmsnorm_quant) ||
        !get_fn("gdn_conv1d_silu_step_kernel", cuda_->fn_gdn_conv) ||
        !get_fn("gdn_l2norm_qk_kernel", cuda_->fn_gdn_l2norm) ||
        !get_fn("gdn_recurrent_step_kernel", cuda_->fn_gdn_step) ||
        !get_fn("gqa_qknorm_rope_kv_write_kernel", cuda_->fn_gqa_qknorm_rope) ||
        !get_fn("gqa_decode_attn_gate_kernel", cuda_->fn_gqa_attn) ||
        !get_fn("moe_router_topk_softmax_kernel", cuda_->fn_moe_router) ||
        !get_fn("fused_swiglu_f32_kernel", cuda_->fn_swiglu) ||
        !get_fn("shared_expert_gate_add_kernel", cuda_->fn_sh_gate_add) ||
        !get_fn("mxfp4_moe_gate_up_swiglu_kernel", cuda_->fn_mxfp4_gate_up) ||
        !get_fn("mxfp4_moe_down_weighted_add_kernel", cuda_->fn_mxfp4_down) ||
        !get_fn("argmax_stage1_kernel", cuda_->fn_argmax1) ||
        !get_fn("argmax_stage2_kernel", cuda_->fn_argmax2) ||
        !get_fn("vec_add_f32_kernel", cuda_->fn_vec_add)) {
        return false;
    }

    const size_t H = cfg_.hidden_dim;
    const size_t I = cfg_.moe_intermediate;
    const size_t SI = cfg_.shared_intermediate;
    const size_t E = cfg_.num_experts;
    const size_t K = cfg_.top_k;
    const size_t V = cfg_.vocab_size;
    const size_t conv_dim = static_cast<size_t>(cfg_.ssm_k_heads) * cfg_.ssm_state_size * 2U + cfg_.ssm_inner_size;
    const size_t val_dim = cfg_.ssm_inner_size;
    const size_t q_dim = static_cast<size_t>(cfg_.attn_heads) * cfg_.attn_head_dim;
    const size_t kv_dim = static_cast<size_t>(cfg_.attn_kv_heads) * cfg_.attn_head_dim;
    const size_t q8_block_bytes = 36ULL;

    auto q8_row_bytes = [](size_t cols) -> size_t { return (cols / 32ULL) * 34ULL; };

    // Compute exact arena size for ALL scratch + persistent states + ALL non-expert weights
    auto align256 = [](size_t b) -> size_t { return (b + 255ULL) & ~255ULL; };
    const size_t max_q8_x = std::max({ H, SI, val_dim, q_dim });
    const size_t hv_dim_sz = cfg_.ssm_inner_size / cfg_.ssm_v_heads;

    size_t scratch_total =
        align256(H * sizeof(float)) * 6ULL +
        align256((max_q8_x / 32ULL) * q8_block_bytes) +
        align256(conv_dim * sizeof(float)) * 2ULL +
        align256(static_cast<size_t>(cfg_.ssm_k_heads) * cfg_.ssm_state_size * sizeof(float)) * 2ULL +
        align256(val_dim * sizeof(float)) +
        align256(cfg_.ssm_v_heads * sizeof(float)) * 2ULL +
        align256(std::max(val_dim, q_dim) * sizeof(float)) +
        align256((std::max(val_dim, q_dim) / 32ULL) * q8_block_bytes) +
        align256(q_dim * 2ULL * sizeof(float)) +
        align256(kv_dim * sizeof(float)) * 2ULL +
        align256(q_dim * sizeof(float)) * 2ULL +
        align256(SI * sizeof(float)) * 3ULL +
        align256((SI / 32ULL) * q8_block_bytes) +
        align256(E * sizeof(float)) +
        align256(K * sizeof(uint32_t)) +
        align256(K * sizeof(float)) +
        align256(K * I * sizeof(float)) +
        align256((K * I / 32ULL) * q8_block_bytes) +
        align256(V * sizeof(float)) +
        align256(256ULL * sizeof(float)) +
        align256(256ULL * sizeof(uint32_t)) +
        align256(sizeof(uint32_t)) +
        align256(2ULL * sizeof(uint32_t));

    size_t nonexp_total =
        align256(V * q8_row_bytes(H)) +
        align256(H * sizeof(float));

    // Per-layer VRAM breakdown (F32 scalars, Q8_0 matrices, and persistent states) for SAEE budget planning
    std::vector<size_t> layer_nonexp_bytes(cfg_.num_layers, 0);
    std::vector<size_t> layer_state_bytes(cfg_.num_layers, 0);
    size_t all_layers_nonexp = 0;
    size_t all_layers_state = 0;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        size_t l_ne =
            align256(H * sizeof(float)) * 3ULL +
            align256(E * H * sizeof(float)) +
            align256(SI * q8_row_bytes(H)) * 2ULL +
            align256(H * q8_row_bytes(SI));
        size_t l_st = 0;
        if (host_layers_[l].is_recurrent) {
            l_ne +=
                align256(conv_dim * q8_row_bytes(H)) +
                align256(val_dim * q8_row_bytes(H)) +
                align256(cfg_.ssm_v_heads * q8_row_bytes(H)) * 2ULL +
                align256(conv_dim * 4ULL * sizeof(float)) +
                align256(cfg_.ssm_v_heads * sizeof(float)) * 2ULL +
                align256(hv_dim_sz * sizeof(float)) +
                align256(H * q8_row_bytes(val_dim));
            l_st =
                align256(conv_dim * 3ULL * sizeof(float)) +
                align256(static_cast<size_t>(cfg_.ssm_v_heads) * cfg_.ssm_state_size * hv_dim_sz * sizeof(float));
        } else {
            l_ne +=
                align256(q_dim * 2ULL * q8_row_bytes(H)) +
                align256(kv_dim * q8_row_bytes(H)) * 2ULL +
                align256(cfg_.attn_head_dim * sizeof(float)) * 2ULL +
                align256(H * q8_row_bytes(q_dim));
            l_st =
                align256(static_cast<size_t>(cfg_.attn_kv_heads) * max_ctx_ * cfg_.attn_head_dim * sizeof(float)) * 2ULL;
        }
        layer_nonexp_bytes[l] = l_ne;
        layer_state_bytes[l] = l_st;
        all_layers_nonexp += l_ne;
        all_layers_state += l_st;
    }

    // Decide contiguous GPU-resident layer prefix vs zero-copy AVX-512 Host RAM Tier-1 layers
    std::vector<bool> on_gpu_nonexp(cfg_.num_layers, true);
    streamed_nonexp_layers_ = 0;
    saee_active_ = false;

    const size_t full_static_bytes = scratch_total + all_layers_state + nonexp_total + all_layers_nonexp;
    const size_t budget_bytes = vram_budget_mb_ * 1024ULL * 1024ULL;
    size_t saee_expert_cache_cap_limit = std::numeric_limits<size_t>::max();

    if (vram_budget_mb_ > 0 && budget_bytes < full_static_bytes) {
        saee_active_ = true;
        std::fill(on_gpu_nonexp.begin(), on_gpu_nonexp.end(), false);
        // Reserve space for activation scratch + LM head, then fill contiguous prefix 0..split-1
        size_t used_budget = scratch_total + nonexp_total + 4096ULL;
        // Reserve small slack for ExpertFlow cache only if budget allows >8 layers cleanly
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            size_t need = layer_nonexp_bytes[l] + layer_state_bytes[l];
            if (used_budget + need <= budget_bytes) {
                on_gpu_nonexp[l] = true;
                used_budget += need;
            } else {
                break; // Contiguous prefix keeps single GPU->CPU->GPU boundary!
            }
        }
        size_t rem_for_cache = (budget_bytes > used_budget) ? (budget_bytes - used_budget) : 0ULL;
        const size_t single_exp_bytes = static_cast<size_t>(gate_exp_stride_bytes_) * 2ULL + static_cast<size_t>(down_exp_stride_bytes_);
        saee_expert_cache_cap_limit = (single_exp_bytes > 0) ? (rem_for_cache / single_exp_bytes) : 0ULL;

        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            if (on_gpu_nonexp[l]) {
                scratch_total += layer_state_bytes[l];
                nonexp_total += layer_nonexp_bytes[l];
            } else {
                ++streamed_nonexp_layers_;
            }
        }
    } else {
        scratch_total += all_layers_state;
        nonexp_total += all_layers_nonexp;
    }

    // Unified Elastic Tiering ceiling: when vram_budget_mb_ == 0 and model is large, preserve >= 61% VRAM savings
    // (all non-expert attention/SSM layers + initial static MoE prefix + predictive elastic hot-expert slab).
    const size_t elastic_target_ceiling = (vram_budget_mb_ > 0)
        ? budget_bytes
        : ((model_total_bytes_ > 2ULL * 1024ULL * 1024ULL * 1024ULL)
            ? static_cast<size_t>(static_cast<double>(model_total_bytes_) * 0.385)
            : std::numeric_limits<size_t>::max());

    if (!cuda_->init_arena(scratch_total + nonexp_total + 4096ULL)) {
        return false;
    }

    // 1. Sub-allocate persistent activations & output scratch from arena
    size_t state_bytes = 0;
    auto alloc_s = [&](uint64_t& dst, size_t bytes) -> bool {
        dst = cuda_->arena_alloc(bytes);
        if (!dst) return false;
        state_bytes += bytes;
        return true;
    };

    if (!alloc_s(cuda_->d_x, H * sizeof(float)) ||
        !alloc_s(cuda_->d_norm, H * sizeof(float)) ||
        !alloc_s(cuda_->d_x_q8, (max_q8_x / 32ULL) * q8_block_bytes) ||
        !alloc_s(cuda_->d_qkv_mixed, conv_dim * sizeof(float)) ||
        !alloc_s(cuda_->d_qkv_conv, conv_dim * sizeof(float)) ||
        !alloc_s(cuda_->d_q_norm, static_cast<size_t>(cfg_.ssm_k_heads) * cfg_.ssm_state_size * sizeof(float)) ||
        !alloc_s(cuda_->d_k_norm, static_cast<size_t>(cfg_.ssm_k_heads) * cfg_.ssm_state_size * sizeof(float)) ||
        !alloc_s(cuda_->d_z_gate, val_dim * sizeof(float)) ||
        !alloc_s(cuda_->d_beta_raw, cfg_.ssm_v_heads * sizeof(float)) ||
        !alloc_s(cuda_->d_alpha_raw, cfg_.ssm_v_heads * sizeof(float)) ||
        !alloc_s(cuda_->d_attn_pre, std::max(val_dim, q_dim) * sizeof(float)) ||
        !alloc_s(cuda_->d_attn_pre_q8, (std::max(val_dim, q_dim) / 32ULL) * q8_block_bytes) ||
        !alloc_s(cuda_->d_attn_out, H * sizeof(float)) ||
        !alloc_s(cuda_->d_gqa_q_full, q_dim * 2ULL * sizeof(float)) ||
        !alloc_s(cuda_->d_gqa_k, kv_dim * sizeof(float)) ||
        !alloc_s(cuda_->d_gqa_v, kv_dim * sizeof(float)) ||
        !alloc_s(cuda_->d_gqa_q_normed, q_dim * sizeof(float)) ||
        !alloc_s(cuda_->d_gqa_gate, q_dim * sizeof(float)) ||
        !alloc_s(cuda_->d_ffn_res, H * sizeof(float)) ||
        !alloc_s(cuda_->d_post_norm, H * sizeof(float)) ||
        !alloc_s(cuda_->d_sh_g, SI * sizeof(float)) ||
        !alloc_s(cuda_->d_sh_u, SI * sizeof(float)) ||
        !alloc_s(cuda_->d_sh_swi, SI * sizeof(float)) ||
        !alloc_s(cuda_->d_sh_swi_q8, (SI / 32ULL) * q8_block_bytes) ||
        !alloc_s(cuda_->d_sh_out, H * sizeof(float)) ||
        !alloc_s(cuda_->d_router_logits, E * sizeof(float)) ||
        !alloc_s(cuda_->d_topk_ids, K * sizeof(uint32_t)) ||
        !alloc_s(cuda_->d_topk_w, K * sizeof(float)) ||
        !alloc_s(cuda_->d_exp_swi, K * I * sizeof(float)) ||
        !alloc_s(cuda_->d_exp_swi_q8, (K * I / 32ULL) * q8_block_bytes) ||
        !alloc_s(cuda_->d_moe_cpu_out, H * sizeof(float)) ||
        !alloc_s(cuda_->d_logits, V * sizeof(float)) ||
        !alloc_s(cuda_->d_argmax_vals, 256ULL * sizeof(float)) ||
        !alloc_s(cuda_->d_argmax_ids, 256ULL * sizeof(uint32_t)) ||
        !alloc_s(cuda_->d_out_token, sizeof(uint32_t)) ||
        !alloc_s(cuda_->d_pos_seq, 2ULL * sizeof(uint32_t)) ||
        !alloc_s(cuda_->d_hit_slots, K * sizeof(uint32_t)) ||
        !alloc_s(cuda_->d_hit_w, K * sizeof(float))) {
        return false;
    }

    // Allocate pinned host staging buffers for zero-copy WDDM DMA transfers
    cuda_->p_x_in = cuda_->alloc_pinned<float>(H);
    cuda_->p_pos_seq = cuda_->alloc_pinned<uint32_t>(2);
    cuda_->p_post_norm = cuda_->alloc_pinned<float>(H);
    cuda_->p_topk_ids = cuda_->alloc_pinned<uint32_t>(K);
    cuda_->p_topk_w = cuda_->alloc_pinned<float>(K);
    cuda_->p_hit_slots = cuda_->alloc_pinned<uint32_t>(K);
    cuda_->p_hit_w = cuda_->alloc_pinned<float>(K);
    cuda_->p_moe_out = cuda_->alloc_pinned<float>(H);
    cuda_->p_out_tok = cuda_->alloc_pinned<uint32_t>(1);
    cuda_->p_dma_gate = cuda_->alloc_pinned<uint8_t>(CudaCtx::DMA_STAGE_SLOTS * gate_exp_stride_bytes_);
    cuda_->p_dma_up = cuda_->alloc_pinned<uint8_t>(CudaCtx::DMA_STAGE_SLOTS * gate_exp_stride_bytes_);
    cuda_->p_dma_down = cuda_->alloc_pinned<uint8_t>(CudaCtx::DMA_STAGE_SLOTS * down_exp_stride_bytes_);
    pinned_dma_active_ = (cuda_->p_dma_gate != nullptr && cuda_->p_dma_up != nullptr && cuda_->p_dma_down != nullptr);

    // 2. Upload output head (output.weight + output_norm.weight); keep token_embd on host mmap!
    size_t w_bytes = 0;
    auto up_w = [&](uint64_t& dst, const void* src, size_t bytes) -> bool {
        if (!cuda_->upload_arena(dst, src, bytes)) return false;
        w_bytes += bytes;
        return true;
    };

    if (!up_w(cuda_->d_output_w, host_output_w_, V * q8_row_bytes(H)) ||
        !up_w(cuda_->d_output_norm, host_output_norm_, H * sizeof(float))) {
        return false;
    }

    // 3. Upload GPU-tier layer weights/states and allocate CPU-tier layer states in host RAM
    dev_layers_.assign(cfg_.num_layers, DeviceLayerWeights{});
    cpu_conv_hist_.assign(cfg_.num_layers, {});
    cpu_ssm_state_.assign(cfg_.num_layers, {});
    cpu_k_cache_.assign(cfg_.num_layers, {});
    cpu_v_cache_.assign(cfg_.num_layers, {});

    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const auto& hw = host_layers_[l];
        auto& dw = dev_layers_[l];
        if (!on_gpu_nonexp[l]) {
            dw.on_cpu_tier = true;
            if (hw.is_recurrent) {
                cpu_conv_hist_[l].assign(conv_dim * 3U, 0.0f);
                cpu_ssm_state_[l].assign(static_cast<size_t>(cfg_.ssm_v_heads) * cfg_.ssm_state_size * hv_dim_sz, 0.0f);
            } else {
                cpu_k_cache_[l].assign(static_cast<size_t>(cfg_.attn_kv_heads) * max_ctx_ * cfg_.attn_head_dim, 0.0f);
                cpu_v_cache_[l].assign(static_cast<size_t>(cfg_.attn_kv_heads) * max_ctx_ * cfg_.attn_head_dim, 0.0f);
            }
            continue;
        }

        if (!up_w(dw.attn_norm, hw.attn_norm, H * sizeof(float)) ||
            !up_w(dw.post_attn_norm, hw.post_attn_norm, H * sizeof(float)) ||
            !up_w(dw.ffn_gate_inp, hw.ffn_gate_inp, E * H * sizeof(float)) ||
            !up_w(dw.ffn_gate_inp_shexp, hw.ffn_gate_inp_shexp, H * sizeof(float)) ||
            !up_w(dw.ffn_gate_shexp, hw.ffn_gate_shexp, SI * q8_row_bytes(H)) ||
            !up_w(dw.ffn_up_shexp, hw.ffn_up_shexp, SI * q8_row_bytes(H)) ||
            !up_w(dw.ffn_down_shexp, hw.ffn_down_shexp, H * q8_row_bytes(SI))) {
            return false;
        }

        if (hw.is_recurrent) {
            if (!up_w(dw.attn_qkv, hw.attn_qkv, conv_dim * q8_row_bytes(H)) ||
                !up_w(dw.attn_gate, hw.attn_gate, val_dim * q8_row_bytes(H)) ||
                !up_w(dw.ssm_alpha, hw.ssm_alpha, cfg_.ssm_v_heads * q8_row_bytes(H)) ||
                !up_w(dw.ssm_beta, hw.ssm_beta, cfg_.ssm_v_heads * q8_row_bytes(H)) ||
                !up_w(dw.ssm_conv1d, hw.ssm_conv1d, conv_dim * 4ULL * sizeof(float)) ||
                !up_w(dw.ssm_a, hw.ssm_a, cfg_.ssm_v_heads * sizeof(float)) ||
                !up_w(dw.ssm_dt_bias, hw.ssm_dt_bias, cfg_.ssm_v_heads * sizeof(float)) ||
                !up_w(dw.ssm_norm, hw.ssm_norm, hv_dim_sz * sizeof(float)) ||
                !up_w(dw.ssm_out, hw.ssm_out, H * q8_row_bytes(val_dim)) ||
                !alloc_s(dw.ssm_conv_hist, conv_dim * 3ULL * sizeof(float)) ||
                !alloc_s(dw.ssm_state, static_cast<size_t>(cfg_.ssm_v_heads) * cfg_.ssm_state_size * hv_dim_sz * sizeof(float))) {
                return false;
            }
        } else {
            if (!up_w(dw.attn_q, hw.attn_q, q_dim * 2ULL * q8_row_bytes(H)) ||
                !up_w(dw.attn_k, hw.attn_k, kv_dim * q8_row_bytes(H)) ||
                !up_w(dw.attn_v, hw.attn_v, kv_dim * q8_row_bytes(H)) ||
                !up_w(dw.attn_q_norm, hw.attn_q_norm, cfg_.attn_head_dim * sizeof(float)) ||
                !up_w(dw.attn_k_norm, hw.attn_k_norm, cfg_.attn_head_dim * sizeof(float)) ||
                !up_w(dw.attn_output, hw.attn_output, H * q8_row_bytes(q_dim)) ||
                !alloc_s(dw.k_cache, static_cast<size_t>(cfg_.attn_kv_heads) * max_ctx_ * cfg_.attn_head_dim * sizeof(float)) ||
                !alloc_s(dw.v_cache, static_cast<size_t>(cfg_.attn_kv_heads) * max_ctx_ * cfg_.attn_head_dim * sizeof(float))) {
                return false;
            }
        }
    }

    // 4. Fill VRAM dynamically with MoE routed experts (MXFP4) until reserve/budget is reached
    const size_t reserve_bytes = vram_reserve_mb_ * 1024ULL * 1024ULL;
    const size_t gate_exp_total = static_cast<size_t>(E) * gate_exp_stride_bytes_;
    const size_t down_exp_total = static_cast<size_t>(E) * down_exp_stride_bytes_;
    const size_t layer_exp_bytes = gate_exp_total * 2ULL + down_exp_total;

    gpu_moe_layers_ = 0;
    cpu_overflow_moe_layers_ = 0;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (!on_gpu_nonexp[l]) {
            cpu_overflow_moe_layers_++;
            continue;
        }
        if (saee_active_) {
            size_t used_now = w_bytes + state_bytes;
            if (used_now + layer_exp_bytes > budget_bytes) {
                cpu_overflow_moe_layers_++;
                continue;
            }
        } else {
            // Unified Self-Optimizing Engine: keep ALL attention/GDN layers on GPU and dedicate MoE VRAM budget
            // to the Predictive Elastic Hot-Expert Cache across all layers (maximizing global hit rate per MiB).
            cpu_overflow_moe_layers_++;
            continue;
        }
        size_t free_b = 0, tot_b = 0;
        if (cuda_->f_cuMemGetInfo && cuda_->f_cuMemGetInfo(&free_b, &tot_b) == 0) {
            vram_total_bytes_ = tot_b;
            if (free_b < layer_exp_bytes + reserve_bytes) {
                cpu_overflow_moe_layers_++;
                continue;
            }
        }

        auto& dw = dev_layers_[l];
        const auto& hw = host_layers_[l];
        uint64_t pg = 0, pu = 0, pd = 0;
        pg = cuda_->alloc(gate_exp_total);
        pu = pg ? cuda_->alloc(gate_exp_total) : 0;
        pd = pu ? cuda_->alloc(down_exp_total) : 0;
        if (!pg || !pu || !pd) {
            if (pg) { cuda_->f_cuMemFree(pg); cuda_->owned_allocs.pop_back(); }
            if (pu) { cuda_->f_cuMemFree(pu); cuda_->owned_allocs.pop_back(); }
            if (pd) { cuda_->f_cuMemFree(pd); cuda_->owned_allocs.pop_back(); }
            cpu_overflow_moe_layers_++;
            continue;
        }
        if (cuda_->f_cuMemcpyHtoD(pg, hw.ffn_gate_exps, gate_exp_total) != 0 ||
            cuda_->f_cuMemcpyHtoD(pu, hw.ffn_up_exps, gate_exp_total) != 0 ||
            cuda_->f_cuMemcpyHtoD(pd, hw.ffn_down_exps, down_exp_total) != 0) {
            cpu_overflow_moe_layers_++;
            continue;
        }
        dw.ffn_gate_exps = pg;
        dw.ffn_up_exps = pu;
        dw.ffn_down_exps = pd;
        dw.experts_on_gpu = true;
        w_bytes += layer_exp_bytes;
        gpu_moe_layers_++;
    }

    // 4b. ExpertFlow (arXiv:2410.17954) + WDMoE (arXiv:2405.03131) hot-expert VRAM cache:
    // Reclaim spare VRAM strictly above reserve_bytes (plus 4 MiB WDDM slack) as a single
    // contiguous slab storing individual hot MXFP4 experts from CPU-overflow layers.
    exp_cache_cap_ = 0;
    exp_cache_used_ = 0;
    if (const char* env_skip = std::getenv("NEXUS_EXPERT_SKIP_RATIO")) {
        float sr = std::strtof(env_skip, nullptr);
        if (sr > 0.0f && sr < 1.0f) expert_skip_ratio_ = sr;
    }
    const bool disable_exp_cache = (std::getenv("NEXUS_NO_EXPERT_CACHE") != nullptr);
    if (saee_active_) {
        size_t budget_rem = (budget_bytes > (w_bytes + state_bytes)) ? (budget_bytes - (w_bytes + state_bytes)) : 0ULL;
        const size_t single_exp_bytes = static_cast<size_t>(gate_exp_stride_bytes_) * 2ULL + static_cast<size_t>(down_exp_stride_bytes_);
        size_t cache_able_layers = 0;
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            if (!dev_layers_[l].on_cpu_tier && !dev_layers_[l].experts_on_gpu) ++cache_able_layers;
        }
        if (cache_able_layers > 0 && single_exp_bytes > 0 && !disable_exp_cache && cuda_->f_cuMemGetInfo) {
            size_t free_c = 0, tot_c = 0;
            if (cuda_->f_cuMemGetInfo(&free_c, &tot_c) == 0 && free_c > reserve_bytes + 4ULL * 1024ULL * 1024ULL) {
                size_t avail = std::min(budget_rem, free_c - reserve_bytes - 4ULL * 1024ULL * 1024ULL);
                uint32_t cap = static_cast<uint32_t>(std::min(avail / single_exp_bytes, cache_able_layers * static_cast<size_t>(E)));
                if (cap > 0) {
                    size_t slab_bytes = static_cast<size_t>(cap) * single_exp_bytes;
                    uint64_t slab = cuda_->alloc(slab_bytes);
                    if (slab) {
                        cuda_->d_exp_cache_gate = slab;
                        cuda_->d_exp_cache_up = slab + static_cast<size_t>(cap) * gate_exp_stride_bytes_;
                        cuda_->d_exp_cache_down = cuda_->d_exp_cache_up + static_cast<size_t>(cap) * gate_exp_stride_bytes_;
                        exp_cache_cap_ = cap;
                        w_bytes += slab_bytes;
                        exp_freq_.assign(cfg_.num_layers, std::vector<uint32_t>(E, 0U));
                        exp_slot_.assign(cfg_.num_layers, std::vector<int32_t>(E, -1));
                        slot_owner_.assign(cap, { -1, -1 });
                        std::cout << "[ExpertFlow] Allocated hot-expert VRAM cache: " << cap
                                  << " MXFP4 experts (" << (slab_bytes / (1024 * 1024))
                                  << " MiB slab) across " << cache_able_layers
                                  << " GPU-attention overflow layers" << std::endl;
                    }
                }
            }
        }
    } else if (!disable_exp_cache && cpu_overflow_moe_layers_ > 0 && cuda_->f_cuMemGetInfo) {
        size_t free_c = 0, tot_c = 0;
        if (cuda_->f_cuMemGetInfo(&free_c, &tot_c) == 0) {
            const size_t single_exp_bytes = static_cast<size_t>(gate_exp_stride_bytes_) * 2ULL + static_cast<size_t>(down_exp_stride_bytes_);
            const size_t slack = 4ULL * 1024ULL * 1024ULL;
            if (single_exp_bytes > 0 && free_c > reserve_bytes + slack + single_exp_bytes) {
                size_t avail = free_c - reserve_bytes - slack;
                if (saee_active_) {
                    size_t budget_rem = (budget_bytes > (w_bytes + state_bytes)) ? (budget_bytes - (w_bytes + state_bytes)) : 0ULL;
                    avail = std::min(avail, budget_rem);
                } else if (elastic_target_ceiling < std::numeric_limits<size_t>::max()) {
                    // Reserve 160 MiB headroom below the initial ceiling for live Elastic Tier expansions
                    size_t elastic_reserve_slack = 160ULL * 1024ULL * 1024ULL;
                    size_t initial_cap_bytes = (elastic_target_ceiling > (w_bytes + state_bytes + elastic_reserve_slack))
                        ? (elastic_target_ceiling - (w_bytes + state_bytes + elastic_reserve_slack))
                        : (single_exp_bytes * 64ULL);
                    avail = std::min(avail, std::max(initial_cap_bytes, single_exp_bytes * 64ULL));
                }
                size_t max_possible = std::min(
                    saee_expert_cache_cap_limit,
                    static_cast<size_t>(cpu_overflow_moe_layers_) * static_cast<size_t>(E)
                );
                uint32_t cap = static_cast<uint32_t>(std::min(avail / single_exp_bytes, max_possible));
                if (cap > 0) {
                    size_t slab_bytes = static_cast<size_t>(cap) * single_exp_bytes;
                    uint64_t slab = cuda_->alloc(slab_bytes);
                    if (slab) {
                        cuda_->d_exp_cache_gate = slab;
                        cuda_->d_exp_cache_up = slab + static_cast<size_t>(cap) * gate_exp_stride_bytes_;
                        cuda_->d_exp_cache_down = cuda_->d_exp_cache_up + static_cast<size_t>(cap) * gate_exp_stride_bytes_;
                        exp_cache_cap_ = cap;
                        w_bytes += slab_bytes;
                        exp_freq_.assign(cfg_.num_layers, std::vector<uint32_t>(E, 0U));
                        exp_slot_.assign(cfg_.num_layers, std::vector<int32_t>(E, -1));
                        slot_owner_.assign(cap, { -1, -1 });
                        std::cout << "[ExpertFlow] Allocated hot-expert VRAM cache: " << cap
                                  << " MXFP4 experts (" << (slab_bytes / (1024 * 1024))
                                  << " MiB slab) across " << cpu_overflow_moe_layers_
                                  << " overflow layers" << std::endl;
                    }
                }
            }
        }
    }

    size_t free_after = 0, tot_after = 0;
    if (cuda_->f_cuMemGetInfo && cuda_->f_cuMemGetInfo(&free_after, &tot_after) == 0) {
        vram_free_after_load_bytes_ = free_after;
        vram_total_bytes_ = tot_after;
    }

    // Initialize Predictive Weight Streaming & Zero-Copy host DMA state
    h_state_ema_.assign(H, 0.0f);
    h_lookahead_logits_.assign(E, 0.0f);
    exp_pred_score_.assign(cfg_.num_layers, std::vector<float>(E, 0.0f));
    exp_predicted_tag_.assign(cfg_.num_layers, std::vector<uint8_t>(E, 0U));
    confidence_streak_ = 0;
    elastic_expansions_ = 0;
    predictive_prefetches_ = 0;
    predictive_hits_ = 0;
    dma_stage_cursor_ = 0;

    // Zero-Copy optimization: attempt cuMemHostRegister on overflow expert slabs when OS permits
    if (cuda_->f_cuMemHostRegister && std::getenv("NEXUS_ENABLE_HOST_REGISTER") != nullptr) {
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            if (dev_layers_[l].experts_on_gpu) continue;
            auto try_reg = [&](const void* ptr, size_t sz) {
                void* p = const_cast<void*>(ptr);
                if (p && sz > 0 && cuda_->f_cuMemHostRegister(p, sz, 0x02U /* CU_MEMHOSTREGISTER_DEVICEMAP */) == 0) {
                    cuda_->registered_host_ptrs.push_back(p);
                }
            };
            try_reg(host_layers_[l].ffn_gate_exps, gate_exp_total);
            try_reg(host_layers_[l].ffn_up_exps, gate_exp_total);
            try_reg(host_layers_[l].ffn_down_exps, down_exp_total);
        }
    }
    // Pre-touch 4 KB pages of CPU-overflow MoE experts once at load when overflow set fits fast in RAM
    if (cpu_overflow_moe_layers_ <= 12) {
        volatile uint8_t sink = 0;
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            if (dev_layers_[l].experts_on_gpu) continue;
            const auto& hw = host_layers_[l];
            for (size_t off = 0; off < gate_exp_total; off += 4096) sink ^= hw.ffn_gate_exps[off];
            for (size_t off = 0; off < gate_exp_total; off += 4096) sink ^= hw.ffn_up_exps[off];
            for (size_t off = 0; off < down_exp_total; off += 4096) sink ^= hw.ffn_down_exps[off];
        }
        (void)sink;
    }
    vram_weights_bytes_ = w_bytes;
    vram_state_bytes_ = state_bytes;
    return true;
}

void Qwen35MoeEngine::release_cuda() {
    if (!cuda_) return;
    if (cuda_->f_cuCtxSetCurrent && cuda_->ctx) {
        cuda_->f_cuCtxSetCurrent(cuda_->ctx);
    }
    cuda_->destroy_graphs();
    if (cuda_->f_cuMemHostUnregister) {
        for (void* rp : cuda_->registered_host_ptrs) {
            if (rp) cuda_->f_cuMemHostUnregister(rp);
        }
    }
    cuda_->registered_host_ptrs.clear();
    if (cuda_->f_cuMemFreeHost) {
        for (void* p : cuda_->pinned_allocs) {
            if (p) cuda_->f_cuMemFreeHost(p);
        }
    }
    cuda_->pinned_allocs.clear();
    if (cuda_->f_cuMemFree) {
        for (uint64_t ptr : cuda_->owned_allocs) {
            if (ptr) cuda_->f_cuMemFree(ptr);
        }
    }
    cuda_->owned_allocs.clear();
    if (cuda_->ev_copy_done && cuda_->f_cuEventDestroy) {
        cuda_->f_cuEventDestroy(cuda_->ev_copy_done);
        cuda_->ev_copy_done = nullptr;
    }
    if (cuda_->copy_stream && cuda_->f_cuStreamDestroy) {
        cuda_->f_cuStreamDestroy(cuda_->copy_stream);
        cuda_->copy_stream = nullptr;
    }
    if (cuda_->module && cuda_->f_cuModuleUnload) {
        cuda_->f_cuModuleUnload(cuda_->module);
        cuda_->module = nullptr;
    }
    if (cuda_->stream && cuda_->f_cuStreamDestroy) {
        cuda_->f_cuStreamDestroy(cuda_->stream);
        cuda_->stream = nullptr;
    }
    if (cuda_->ctx && cuda_->f_cuCtxDestroy) {
        cuda_->f_cuCtxDestroy(cuda_->ctx);
        cuda_->ctx = nullptr;
    }
    if (cuda_->lib) {
        NX_CU_FREE(cuda_->lib);
        cuda_->lib = nullptr;
    }
    cuda_.reset();
}

void Qwen35MoeEngine::start_worker_pool() {
    size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
    // Empirically tuned on Ryzen 7 7840HS (16 logical / 8 physical cores): 12 threads
    // saturates DDR5 bandwidth while leaving scheduling headroom for Windows + WDDM CUDA.
    size_t target_threads = (hw >= 12) ? std::min<size_t>(12, hw) : hw;
    if (const char* env_t = std::getenv("NEXUS_CPU_THREADS")) {
        int v = std::atoi(env_t);
        if (v >= 1 && v <= 64) target_threads = static_cast<size_t>(v);
    }
    size_t n_workers = (target_threads > 1) ? (target_threads - 1) : 0;
    workers_.reserve(n_workers);
    for (size_t i = 0; i < n_workers; ++i) {
        workers_.emplace_back([this, i, target_threads]() {
            uint64_t seen = 0;
            uint32_t idle_spins = 0;
            for (;;) {
                while (!pool_stop_.load(std::memory_order_acquire) &&
                       !pool_spin_mode_.load(std::memory_order_acquire) &&
                       pool_gen_.load(std::memory_order_acquire) == seen) {
                    idle_spins = 0;
                    std::unique_lock<std::mutex> lk(pool_mu_);
                    pool_cv_.wait(lk, [&]() {
                        return pool_stop_.load(std::memory_order_relaxed) ||
                               pool_spin_mode_.load(std::memory_order_relaxed) ||
                               pool_gen_.load(std::memory_order_relaxed) != seen;
                    });
                }
                if (pool_stop_.load(std::memory_order_acquire)) return;

                uint64_t gen = pool_gen_.load(std::memory_order_acquire);
                if (gen == seen) {
                    if (++idle_spins < 4096U) {
#if defined(__x86_64__) || defined(_M_X64)
                        _mm_pause();
#endif
                    } else {
                        std::this_thread::yield();
                    }
                    continue;
                }
                idle_spins = 0;
                seen = gen;
                const size_t total = pool_total_items_;
                const size_t worker_idx = i + 1;
                const size_t chunk = (total + target_threads - 1) / target_threads;
                const size_t b = worker_idx * chunk;
                const size_t e = std::min(total, b + chunk);
                if (b < e && pool_task_) pool_task_(b, e);
                if (pool_done_count_.fetch_add(1, std::memory_order_acq_rel) + 1 == workers_.size()) {
                    if (!pool_spin_mode_.load(std::memory_order_relaxed)) {
                        std::lock_guard<std::mutex> lk(pool_mu_);
                        pool_done_cv_.notify_one();
                    }
                }
            }
        });
    }
}

void Qwen35MoeEngine::stop_worker_pool() {
    if (workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_spin_mode_.store(false, std::memory_order_release);
        pool_stop_.store(true, std::memory_order_release);
    }
    pool_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
}

void Qwen35MoeEngine::set_pool_spin_mode(bool active) {
    if (workers_.empty()) return;
    if (active) {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_spin_mode_.store(true, std::memory_order_release);
        pool_cv_.notify_all();
    } else {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_spin_mode_.store(false, std::memory_order_release);
        pool_cv_.notify_all();
    }
}

void Qwen35MoeEngine::parallel_for(size_t total, const std::function<void(size_t, size_t)>& fn) {
    if (total == 0) return;
    if (workers_.empty() || total < 16) {
        fn(0, total);
        return;
    }
    size_t hw = workers_.size() + 1;
    size_t chunk = (total + hw - 1) / hw;
    pool_task_ = fn;
    pool_total_items_ = total;
    pool_done_count_.store(0, std::memory_order_relaxed);
    const bool spinning = pool_spin_mode_.load(std::memory_order_relaxed);
    if (spinning) {
        pool_gen_.fetch_add(1, std::memory_order_release);
    } else {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_gen_.fetch_add(1, std::memory_order_release);
        pool_cv_.notify_all();
    }
    fn(0, std::min(total, chunk));
    if (spinning) {
        uint32_t wait_spins = 0;
        while (pool_done_count_.load(std::memory_order_acquire) < workers_.size()) {
            if (++wait_spins < 4096U) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            } else {
                std::this_thread::yield();
            }
        }
    } else {
        std::unique_lock<std::mutex> lk(pool_mu_);
        pool_done_cv_.wait(lk, [&]() { return pool_done_count_.load(std::memory_order_acquire) == workers_.size(); });
    }
}

void Qwen35MoeEngine::reset_state() {
    if (cuda_active_ && cuda_) {
        const size_t conv_dim = static_cast<size_t>(cfg_.ssm_k_heads) * cfg_.ssm_state_size * 2U + cfg_.ssm_inner_size;
        const size_t hv_dim = cfg_.ssm_inner_size / cfg_.ssm_v_heads;
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            auto& dw = dev_layers_[l];
            if (dw.on_cpu_tier) {
                if (l < cpu_conv_hist_.size()) std::fill(cpu_conv_hist_[l].begin(), cpu_conv_hist_[l].end(), 0.0f);
                if (l < cpu_ssm_state_.size()) std::fill(cpu_ssm_state_[l].begin(), cpu_ssm_state_[l].end(), 0.0f);
                if (l < cpu_k_cache_.size()) std::fill(cpu_k_cache_[l].begin(), cpu_k_cache_[l].end(), 0.0f);
                if (l < cpu_v_cache_.size()) std::fill(cpu_v_cache_[l].begin(), cpu_v_cache_[l].end(), 0.0f);
                continue;
            }
            if (host_layers_[l].is_recurrent) {
                if (cuda_->f_cuMemsetD8) {
                    if (dw.ssm_conv_hist) cuda_->f_cuMemsetD8(dw.ssm_conv_hist, 0, conv_dim * 3ULL * sizeof(float));
                    if (dw.ssm_state) cuda_->f_cuMemsetD8(dw.ssm_state, 0, static_cast<size_t>(cfg_.ssm_v_heads) * cfg_.ssm_state_size * hv_dim * sizeof(float));
                }
            } else {
                if (cuda_->f_cuMemsetD8) {
                    if (dw.k_cache) cuda_->f_cuMemsetD8(dw.k_cache, 0, static_cast<size_t>(cfg_.attn_kv_heads) * max_ctx_ * cfg_.attn_head_dim * sizeof(float));
                    if (dw.v_cache) cuda_->f_cuMemsetD8(dw.v_cache, 0, static_cast<size_t>(cfg_.attn_kv_heads) * max_ctx_ * cfg_.attn_head_dim * sizeof(float));
                }
            }
        }
    } else {
        for (auto& v : cpu_conv_hist_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : cpu_ssm_state_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : cpu_k_cache_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : cpu_v_cache_) std::fill(v.begin(), v.end(), 0.0f);
    }
}

void Qwen35MoeEngine::compute_cpu_overflow_moe(
    uint32_t layer_idx,
    const float* post_norm,
    const uint32_t* topk_ids,
    const float* topk_w,
    size_t num_selected,
    float* out_moe
) {
    const auto& hw = host_layers_[layer_idx];
    const size_t H = cfg_.hidden_dim;
    const size_t I = cfg_.moe_intermediate;
    const size_t K = num_selected;
    if (K == 0) {
        std::fill(out_moe, out_moe + H, 0.0f);
        return;
    }
    const size_t g_bpr = H / 32;
    const size_t d_bpr = I / 32;

    if (h_swi_all_.size() < K * I) h_swi_all_.resize(K * I);
    float* swi_all = h_swi_all_.data();

    // Parallelize fused gate+up+SwiGLU across all K * I rows (inline AVX-512F+BW / AVX2, single x load!)
    parallel_for(K * I, [&](size_t b, size_t e) {
        for (size_t idx = b; idx < e; ++idx) {
            size_t k = idx / I;
            size_t r = idx % I;
            uint32_t eid = topk_ids[k];
            const auto* g_row = reinterpret_cast<const BlockMXFP4*>(hw.ffn_gate_exps + static_cast<size_t>(eid) * gate_exp_stride_bytes_) + r * g_bpr;
            const auto* u_row = reinterpret_cast<const BlockMXFP4*>(hw.ffn_up_exps + static_cast<size_t>(eid) * gate_exp_stride_bytes_) + r * g_bpr;
            float gv = 0.0f, uv = 0.0f;
            dot_mxfp4_gate_up_row_inline(g_row, u_row, post_norm, g_bpr, gv, uv);
            swi_all[idx] = silu_f32(gv) * uv;
        }
    });

    // Parallelize down weighted accumulation across H rows (inline AVX-512F+BW / AVX2, zero locks/atomics!)
    parallel_for(H, [&](size_t b, size_t e) {
        for (size_t r = b; r < e; ++r) {
            float acc = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                uint32_t eid = topk_ids[k];
                const auto* d_row = reinterpret_cast<const BlockMXFP4*>(hw.ffn_down_exps + static_cast<size_t>(eid) * down_exp_stride_bytes_) + r * d_bpr;
                acc += topk_w[k] * dot_mxfp4_f32_row_inline(d_row, swi_all + k * I, d_bpr);
            }
            out_moe[r] = acc;
        }
    });
}

bool Qwen35MoeEngine::enqueue_async_expert_upload(uint32_t target_layer, uint32_t eid, int32_t slot) {
    if (!cuda_active_ || !cuda_ || target_layer >= cfg_.num_layers || eid >= cfg_.num_experts || slot < 0) {
        return false;
    }
    auto& c = *cuda_;
    const auto& hw = host_layers_[target_layer];
    const size_t g_off = static_cast<size_t>(eid) * gate_exp_stride_bytes_;
    const size_t d_off = static_cast<size_t>(eid) * down_exp_stride_bytes_;
    const uint64_t dst_g = c.d_exp_cache_gate + static_cast<size_t>(slot) * gate_exp_stride_bytes_;
    const uint64_t dst_u = c.d_exp_cache_up + static_cast<size_t>(slot) * gate_exp_stride_bytes_;
    const uint64_t dst_d = c.d_exp_cache_down + static_cast<size_t>(slot) * down_exp_stride_bytes_;

    const uint8_t* src_g = hw.ffn_gate_exps + g_off;
    const uint8_t* src_u = hw.ffn_up_exps + g_off;
    const uint8_t* src_d = hw.ffn_down_exps + d_off;

    void* xfer_stream = c.copy_stream ? c.copy_stream : c.stream;
    if (c.p_dma_gate && c.p_dma_up && c.p_dma_down && c.f_cuMemcpyHtoDAsync && xfer_stream) {
        size_t s_idx = dma_stage_cursor_ % CudaCtx::DMA_STAGE_SLOTS;
        if (s_idx == 0 && dma_stage_cursor_ > 0 && c.f_cuStreamSynchronize) {
            c.f_cuStreamSynchronize(xfer_stream); // Fence bounce ring wrap-around cleanly (zero overwrite)
        }
        ++dma_stage_cursor_;
        uint8_t* st_g = c.p_dma_gate + s_idx * gate_exp_stride_bytes_;
        uint8_t* st_u = c.p_dma_up + s_idx * gate_exp_stride_bytes_;
        uint8_t* st_d = c.p_dma_down + s_idx * down_exp_stride_bytes_;
        std::memcpy(st_g, src_g, gate_exp_stride_bytes_);
        std::memcpy(st_u, src_u, gate_exp_stride_bytes_);
        std::memcpy(st_d, src_d, down_exp_stride_bytes_);
        if (c.f_cuMemcpyHtoDAsync(dst_g, st_g, gate_exp_stride_bytes_, xfer_stream) != 0 ||
            c.f_cuMemcpyHtoDAsync(dst_u, st_u, gate_exp_stride_bytes_, xfer_stream) != 0 ||
            c.f_cuMemcpyHtoDAsync(dst_d, st_d, down_exp_stride_bytes_, xfer_stream) != 0) {
            return false;
        }
        if (c.ev_copy_done && c.f_cuEventRecord) {
            c.f_cuEventRecord(c.ev_copy_done, xfer_stream);
        }
        return true;
    }

    return (c.f_cuMemcpyHtoD(dst_g, src_g, gate_exp_stride_bytes_) == 0 &&
            c.f_cuMemcpyHtoD(dst_u, src_u, gate_exp_stride_bytes_) == 0 &&
            c.f_cuMemcpyHtoD(dst_d, src_d, down_exp_stride_bytes_) == 0);
}

void Qwen35MoeEngine::predict_next_horizon_experts(
    uint32_t current_layer,
    const float* hidden_state,
    size_t max_prefetch_per_layer
) {
    if (!cuda_active_ || !cuda_ || exp_cache_cap_ == 0 || !hidden_state || max_prefetch_per_layer == 0) return;

    const size_t H = cfg_.hidden_dim;
    const size_t E = cfg_.num_experts;
    if (h_state_ema_.size() < H) h_state_ema_.assign(H, 0.0f);
    for (size_t i = 0; i < H; ++i) {
        h_state_ema_[i] = 0.65f * h_state_ema_[i] + 0.35f * hidden_state[i];
    }

    // Look ahead cleanly across the next layer within the 5-10 token predictive horizon.
    // Enforce per-token transfer cap & eviction hysteresis to eliminate PCIe thrashing.
    if (prefetches_this_token_ >= 8U) return;
    const uint32_t tl = current_layer + 1U;
    if (tl >= cfg_.num_layers || dev_layers_[tl].on_cpu_tier || dev_layers_[tl].experts_on_gpu) return;

    const float* gate_w = host_layers_[tl].ffn_gate_inp;
    if (!gate_w) return;

    std::vector<std::pair<float, uint32_t>> ranked;
    ranked.reserve(E);
    const float horizon_decay = 1.0f - (1.0f / static_cast<float>(std::max<size_t>(5, predictive_horizon_tokens_)));
    for (uint32_t e = 0; e < E; ++e) {
        if (exp_slot_[tl][e] >= 0) continue; // Already resident in VRAM slab
        const float* wrow = gate_w + static_cast<size_t>(e) * H;
        float dot = 0.0f;
        for (size_t j = 0; j < H; j += 32) {
            dot += wrow[j] * h_state_ema_[j];
        }
        float score = 0.35f * dot + 0.65f * static_cast<float>(exp_freq_[tl][e]);
        exp_pred_score_[tl][e] = horizon_decay * exp_pred_score_[tl][e] + (1.0f - horizon_decay) * score;
        ranked.emplace_back(exp_pred_score_[tl][e], e);
    }
    if (ranked.empty()) return;
    size_t top_m = std::min(max_prefetch_per_layer, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + top_m, ranked.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    size_t uploaded = 0;
    for (size_t idx = 0; idx < top_m && uploaded < max_prefetch_per_layer && prefetches_this_token_ < 8U; ++idx) {
        uint32_t eid = ranked[idx].second;
        int32_t slot = -1;
        if (exp_cache_used_ < exp_cache_cap_) {
            slot = static_cast<int32_t>(exp_cache_used_++);
        } else {
            // Require strong frequency hysteresis (+3) so warm Zipf experts never thrash!
            uint32_t min_f = std::numeric_limits<uint32_t>::max();
            int32_t min_s = -1;
            for (uint32_t s = 0; s < exp_cache_cap_; ++s) {
                auto [ol, oe] = slot_owner_[s];
                if (ol < 0 || oe < 0 || static_cast<uint32_t>(ol) == current_layer || static_cast<uint32_t>(ol) == tl) {
                    continue;
                }
                uint32_t cf = exp_freq_[ol][oe];
                if (cf < min_f) {
                    min_f = cf;
                    min_s = static_cast<int32_t>(s);
                }
            }
            if (min_s < 0 || exp_freq_[tl][eid] + 2U <= min_f + 3U) break;
            auto [ol, oe] = slot_owner_[min_s];
            exp_slot_[ol][oe] = -1;
            exp_predicted_tag_[ol][oe] = 0U;
            slot = min_s;
        }

        if (enqueue_async_expert_upload(tl, eid, slot)) {
            slot_owner_[slot] = { static_cast<int32_t>(tl), static_cast<int32_t>(eid) };
            exp_slot_[tl][eid] = slot;
            exp_predicted_tag_[tl][eid] = 1U;
            ++predictive_prefetches_;
            ++prefetches_this_token_;
            ++uploaded;
        } else {
            slot_owner_[slot] = { -1, -1 };
            break;
        }
    }
}

bool Qwen35MoeEngine::try_elastic_expand(size_t extra_slots) {
    if (!cuda_active_ || !cuda_ || extra_slots == 0 || elastic_expansions_ >= max_elastic_slabs_) return false;
    auto& c = *cuda_;
    if (!c.f_cuMemAlloc || !c.f_cuMemGetInfo) return false;

    const size_t single_exp_bytes = static_cast<size_t>(gate_exp_stride_bytes_) * 2ULL + static_cast<size_t>(down_exp_stride_bytes_);
    if (single_exp_bytes == 0) return false;

    size_t old_cap = exp_cache_cap_;
    size_t new_cap = old_cap + extra_slots;
    size_t new_slab_bytes = new_cap * single_exp_bytes;
    size_t old_slab_bytes = old_cap * single_exp_bytes;
    size_t reserve_bytes = vram_reserve_mb_ * 1024ULL * 1024ULL;
    size_t free_b = 0, tot_b = 0;
    if (c.f_cuMemGetInfo(&free_b, &tot_b) != 0) return false;

    // Ensure GPU headroom AND maintain >= 60.5% VRAM savings on large models unless relaxed
    if (free_b < new_slab_bytes + reserve_bytes + 16ULL * 1024ULL * 1024ULL) return false;
    if (model_total_bytes_ > 2ULL * 1024ULL * 1024ULL * 1024ULL) {
        size_t max_allowed_vram = static_cast<size_t>(static_cast<double>(model_total_bytes_) * 0.398);
        if (vram_weights_bytes_ + vram_state_bytes_ + (new_slab_bytes - old_slab_bytes) > max_allowed_vram) {
            return false;
        }
    }

    if (c.f_cuStreamSynchronize) {
        if (c.stream) c.f_cuStreamSynchronize(c.stream);
        if (c.copy_stream) c.f_cuStreamSynchronize(c.copy_stream);
    }

    uint64_t new_slab = c.alloc(new_slab_bytes);
    if (!new_slab) return false;
    uint64_t new_gate = new_slab;
    uint64_t new_up = new_slab + new_cap * gate_exp_stride_bytes_;
    uint64_t new_down = new_up + new_cap * gate_exp_stride_bytes_;

    if (old_cap > 0 && c.d_exp_cache_gate && c.f_cuMemcpyDtoDAsync) {
        void* s = c.copy_stream ? c.copy_stream : c.stream;
        c.f_cuMemcpyDtoDAsync(new_gate, c.d_exp_cache_gate, old_cap * gate_exp_stride_bytes_, s);
        c.f_cuMemcpyDtoDAsync(new_up, c.d_exp_cache_up, old_cap * gate_exp_stride_bytes_, s);
        c.f_cuMemcpyDtoDAsync(new_down, c.d_exp_cache_down, old_cap * down_exp_stride_bytes_, s);
        if (c.f_cuStreamSynchronize) c.f_cuStreamSynchronize(s);
    }

    // Free old slab and swap device pointers
    uint64_t old_base = c.d_exp_cache_gate;
    c.d_exp_cache_gate = new_gate;
    c.d_exp_cache_up = new_up;
    c.d_exp_cache_down = new_down;
    if (old_base && c.f_cuMemFree) {
        for (size_t i = 0; i < c.owned_allocs.size(); ++i) {
            if (c.owned_allocs[i] == old_base) {
                c.f_cuMemFree(old_base);
                c.owned_allocs[i] = 0;
                break;
            }
        }
    }

    slot_owner_.resize(new_cap, { -1, -1 });
    exp_cache_cap_ = static_cast<uint32_t>(new_cap);
    vram_weights_bytes_ = (vram_weights_bytes_ - old_slab_bytes) + new_slab_bytes;
    ++elastic_expansions_;
    return true;
}

void Qwen35MoeEngine::promote_hot_experts(size_t max_transfers) {
    if (!cuda_active_ || !cuda_ || exp_cache_cap_ == 0 || cpu_overflow_moe_layers_ == 0) return;
    if (cuda_->f_cuCtxSetCurrent) cuda_->f_cuCtxSetCurrent(cuda_->ctx);

    struct Cand {
        uint32_t freq;
        uint32_t layer;
        uint32_t eid;
    };
    std::vector<Cand> cands;
    cands.reserve(256);
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (dev_layers_[l].experts_on_gpu) continue;
        for (uint32_t e = 0; e < cfg_.num_experts; ++e) {
            uint32_t f = exp_freq_[l][e];
            if (f > 0 && exp_slot_[l][e] < 0) {
                cands.push_back({ f, l, e });
            }
        }
    }
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.freq > b.freq;
    });

    size_t uploaded = 0;
    const size_t limit = (max_transfers == 0) ? exp_cache_cap_ : max_transfers;
    for (const auto& cand : cands) {
        if (uploaded >= limit) break;
        int32_t slot = -1;
        if (exp_cache_used_ < exp_cache_cap_) {
            slot = static_cast<int32_t>(exp_cache_used_++);
        } else {
            // Find coldest cached slot; require +2 frequency hysteresis to prevent thrashing
            uint32_t min_f = std::numeric_limits<uint32_t>::max();
            int32_t min_s = -1;
            for (uint32_t s = 0; s < exp_cache_cap_; ++s) {
                auto [ol, oe] = slot_owner_[s];
                if (ol < 0 || oe < 0) continue;
                uint32_t cf = exp_freq_[ol][oe];
                if (cf < min_f) {
                    min_f = cf;
                    min_s = static_cast<int32_t>(s);
                }
            }
            if (min_s < 0 || cand.freq <= min_f + 2U) break;
            auto [ol, oe] = slot_owner_[min_s];
            exp_slot_[ol][oe] = -1;
            slot = min_s;
        }

        if (enqueue_async_expert_upload(cand.layer, cand.eid, slot)) {
            slot_owner_[slot] = { static_cast<int32_t>(cand.layer), static_cast<int32_t>(cand.eid) };
            exp_slot_[cand.layer][cand.eid] = slot;
            ++uploaded;
        } else {
            slot_owner_[slot] = { -1, -1 };
            break;
        }
    }
    if (uploaded > 0 && cuda_->copy_stream && cuda_->f_cuStreamSynchronize) {
        cuda_->f_cuStreamSynchronize(cuda_->copy_stream);
    }
}

int32_t Qwen35MoeEngine::forward_token_cuda(
    int32_t token_id,
    size_t pos,
    float temperature,
    bool need_logits,
    bool download_logits
) {
    prefetches_this_token_ = 0;
    // Decaying LFU aging every 64 tokens so prefill-phase experts yield smoothly to active decode regimes
    if (pos > 0 && (pos & 63ULL) == 0 && !exp_freq_.empty()) {
        for (auto& lf : exp_freq_) {
            for (uint32_t& f : lf) f >>= 1U;
        }
    }
    auto& c = *cuda_;
    if (c.f_cuCtxSetCurrent) c.f_cuCtxSetCurrent(c.ctx);

    const uint32_t H = cfg_.hidden_dim;
    const uint32_t I = cfg_.moe_intermediate;
    const uint32_t SI = cfg_.shared_intermediate;
    const uint32_t E = cfg_.num_experts;
    const uint32_t K = cfg_.top_k;
    const uint32_t V = cfg_.vocab_size;
    const uint32_t conv_dim = cfg_.ssm_k_heads * cfg_.ssm_state_size * 2U + cfg_.ssm_inner_size;
    const uint32_t val_dim = cfg_.ssm_inner_size;
    const uint32_t q_dim = cfg_.attn_heads * cfg_.attn_head_dim;
    const uint32_t kv_dim = cfg_.attn_kv_heads * cfg_.attn_head_dim;
    const uint32_t nb_h = H / 32U;
    const uint32_t nb_i = I / 32U;
    const uint32_t nb_si = SI / 32U;
    const uint32_t nb_val = val_dim / 32U;
    const uint32_t nb_q = q_dim / 32U;
    uint32_t zero_u32 = 0U;
    uint64_t null_ptr = 0ULL;
    const uint32_t safe_pos = static_cast<uint32_t>(std::min<size_t>(pos, max_ctx_ - 1));
    const uint32_t seq_len = safe_pos + 1U;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.ssm_state_size));

    // 1. Embedding lookup on host mmap -> pinned H2D 8 KB + 8B device [pos, seq_len]
    float* h_in_ptr = c.p_x_in ? c.p_x_in : h_x_.data();
    size_t safe_tok = static_cast<size_t>(std::max<int32_t>(0, token_id)) % V;
    dequant_embd_row(host_token_embd_, dt_token_embd_, safe_tok, H, h_in_ptr);
    c.f_cuMemcpyHtoDAsync(c.d_x, h_in_ptr, H * sizeof(float), c.stream);
    uint32_t pos_seq_local[2] = { safe_pos, seq_len };
    uint32_t* h_ps_ptr = c.p_pos_seq ? c.p_pos_seq : pos_seq_local;
    h_ps_ptr[0] = safe_pos;
    h_ps_ptr[1] = seq_len;
    c.f_cuMemcpyHtoDAsync(c.d_pos_seq, h_ps_ptr, 2ULL * sizeof(uint32_t), c.stream);

    // 2. 40 Hybrid Layers (Gated DeltaNet + Full GQA + Shared Expert + Top-8 MXFP4 MoE)
    static const bool do_prof = (std::getenv("NEXUS_PROFILE") != nullptr);
    static const bool disable_graphs = (std::getenv("NEXUS_NO_GRAPHS") != nullptr);
    double p_gdn = 0.0, p_gqa = 0.0, p_shexp = 0.0, p_gpu_moe = 0.0, p_cpu_d2h = 0.0, p_cpu_moe = 0.0, p_lm = 0.0;
    auto prof_sync = [&]() {
        if (do_prof) c.f_cuStreamSynchronize(c.stream);
        return std::chrono::high_resolution_clock::now();
    };
    auto prof_ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    // Deterministic per-layer ping-pong buffer pointers (required for CUDA Graph capture!)
    auto enqueue_attn_norm_qkv = [&](uint32_t l, uint64_t d_in, uint64_t d_res) {
        const auto& hw = host_layers_[l];
        auto& dw = dev_layers_[l];
        {
            uint32_t dim = H;
            float eps = cfg_.rms_eps;
            void* p[] = { &d_in, &null_ptr, &dw.attn_norm, &null_ptr, &null_ptr, &c.d_x_q8, &dim, &eps };
            c.launch(c.fn_rmsnorm_quant, 1, 1, 256, 1, p);
        }
        if (hw.is_recurrent) {
            uint32_t nb = nb_h;
            uint32_t r_qkv = conv_dim, r_gate = val_dim, r_vh = cfg_.ssm_v_heads;
            void* pqkv[] = { &dw.attn_qkv, &c.d_x_q8, &c.d_qkv_mixed, &r_qkv, &nb, &zero_u32 };
            void* pgate[] = { &dw.attn_gate, &c.d_x_q8, &c.d_z_gate, &r_gate, &nb, &zero_u32 };
            void* pbeta[] = { &dw.ssm_beta, &c.d_x_q8, &c.d_beta_raw, &r_vh, &nb, &zero_u32 };
            void* palpha[] = { &dw.ssm_alpha, &c.d_x_q8, &c.d_alpha_raw, &r_vh, &nb, &zero_u32 };
            c.launch(c.fn_q8_gemv, (r_qkv + 7U) / 8U, 1, 32, 4, pqkv);
            c.launch(c.fn_q8_gemv, (r_gate + 7U) / 8U, 1, 32, 4, pgate);
            c.launch(c.fn_q8_gemv, (r_vh + 7U) / 8U, 1, 32, 4, pbeta);
            c.launch(c.fn_q8_gemv, (r_vh + 7U) / 8U, 1, 32, 4, palpha);

            {
                uint32_t cd = conv_dim;
                void* p[] = { &c.d_qkv_mixed, &dw.ssm_conv1d, &dw.ssm_conv_hist, &c.d_qkv_conv, &cd };
                c.launch(c.fn_gdn_conv, (cd + 255U) / 256U, 1, 256, 1, p);
            }
            {
                uint32_t nkh = cfg_.ssm_k_heads, hk = cfg_.ssm_state_size;
                float qs = q_scale;
                void* p[] = { &c.d_qkv_conv, &c.d_q_norm, &c.d_k_norm, &nkh, &hk, &qs };
                c.launch(c.fn_gdn_l2norm, nkh, 1, 32, 1, p);
            }
            {
                uint32_t nkh = cfg_.ssm_k_heads, nvh = cfg_.ssm_v_heads, hk = cfg_.ssm_state_size;
                uint32_t hv_dim = val_dim / nvh;
                float eps = cfg_.rms_eps;
                uint64_t d_vt = c.d_qkv_conv + static_cast<size_t>(2U * nkh * hk) * sizeof(float);
                void* p[] = {
                    &c.d_q_norm, &c.d_k_norm, &d_vt, &c.d_z_gate,
                    &c.d_beta_raw, &c.d_alpha_raw, &dw.ssm_dt_bias, &dw.ssm_a,
                    &dw.ssm_norm, &dw.ssm_state, &c.d_attn_pre,
                    &nkh, &nvh, &hk, &hv_dim, &eps
                };
                c.launch(c.fn_gdn_step, nvh, 1, hv_dim, 8, p);
            }
            {
                uint32_t nbv = nb_val;
                void* pq[] = { &c.d_attn_pre, &c.d_attn_pre_q8, &nbv };
                c.launch(c.fn_quant_q8_1, (nbv + 7U) / 8U, 1, 32, 8, pq);
                uint32_t r_out = H;
                void* po[] = { &dw.ssm_out, &c.d_attn_pre_q8, &c.d_attn_out, &r_out, &nbv, &zero_u32 };
                c.launch(c.fn_q8_gemv, (r_out + 7U) / 8U, 1, 32, 4, po);
            }
        } else {
            uint32_t nb = nb_h;
            uint32_t rq = q_dim * 2U, rk = kv_dim;
            void* pq[] = { &dw.attn_q, &c.d_x_q8, &c.d_gqa_q_full, &rq, &nb, &zero_u32 };
            void* pk[] = { &dw.attn_k, &c.d_x_q8, &c.d_gqa_k, &rk, &nb, &zero_u32 };
            void* pv[] = { &dw.attn_v, &c.d_x_q8, &c.d_gqa_v, &rk, &nb, &zero_u32 };
            c.launch(c.fn_q8_gemv, (rq + 7U) / 8U, 1, 32, 4, pq);
            c.launch(c.fn_q8_gemv, (rk + 7U) / 8U, 1, 32, 4, pk);
            c.launch(c.fn_q8_gemv, (rk + 7U) / 8U, 1, 32, 4, pv);

            {
                uint32_t mctx = static_cast<uint32_t>(max_ctx_);
                uint32_t nh = cfg_.attn_heads, nkv = cfg_.attn_kv_heads, hd = cfg_.attn_head_dim;
                uint32_t rdim = cfg_.rope_dim;
                float rbase = cfg_.rope_freq_base, eps = cfg_.rms_eps;
                void* p[] = {
                    &c.d_gqa_q_full, &c.d_gqa_k, &c.d_gqa_v, &dw.attn_q_norm, &dw.attn_k_norm,
                    &c.d_gqa_q_normed, &c.d_gqa_gate, &dw.k_cache, &dw.v_cache,
                    &c.d_pos_seq, &mctx, &nh, &nkv, &hd, &rdim, &rbase, &eps
                };
                c.launch(c.fn_gqa_qknorm_rope, nh + nkv, 1, hd, 1, p);
            }
            {
                uint32_t mctx = static_cast<uint32_t>(max_ctx_);
                uint32_t nh = cfg_.attn_heads, nkv = cfg_.attn_kv_heads, hd = cfg_.attn_head_dim;
                void* p[] = {
                    &c.d_gqa_q_normed, &c.d_gqa_gate, &dw.k_cache, &dw.v_cache, &c.d_attn_pre,
                    &c.d_pos_seq, &mctx, &nh, &nkv, &hd
                };
                c.launch(c.fn_gqa_attn, nh, 1, hd, 1, p);
            }
            {
                uint32_t nbq = nb_q;
                void* pq[] = { &c.d_attn_pre, &c.d_attn_pre_q8, &nbq };
                c.launch(c.fn_quant_q8_1, (nbq + 7U) / 8U, 1, 32, 8, pq);
                uint32_t r_out = H;
                void* po[] = { &dw.attn_output, &c.d_attn_pre_q8, &c.d_attn_out, &r_out, &nbq, &zero_u32 };
                c.launch(c.fn_q8_gemv, (r_out + 7U) / 8U, 1, 32, 4, po);
            }
        }
        (void)d_res;
    };

    auto enqueue_post_norm_router = [&](uint32_t l, uint64_t d_in, uint64_t d_res) {
        auto& dw = dev_layers_[l];
        uint32_t dim = H;
        float eps = cfg_.rms_eps;
        void* p[] = { &d_in, &c.d_attn_out, &dw.post_attn_norm, &d_res, &c.d_post_norm, &c.d_x_q8, &dim, &eps };
        c.launch(c.fn_rmsnorm_quant, 1, 1, 256, 1, p);

        uint32_t r_e = E, cols = H;
        void* pr[] = { &dw.ffn_gate_inp, &c.d_post_norm, &c.d_router_logits, &r_e, &cols };
        c.launch(c.fn_f32_gemv, (r_e + 3U) / 4U, 1, 32, 4, pr);
        uint32_t topk = K;
        void* pt[] = { &c.d_router_logits, &c.d_topk_ids, &c.d_topk_w, &r_e, &topk };
        c.launch(c.fn_moe_router, 1, 1, 32, 1, pt);
    };

    auto enqueue_shexp = [&](uint32_t l, uint64_t d_res) {
        auto& dw = dev_layers_[l];
        uint32_t nb = nb_h, r_si = SI, r_h = H, nbsi = nb_si;
        void* psg[] = { &dw.ffn_gate_shexp, &c.d_x_q8, &c.d_sh_g, &r_si, &nb, &zero_u32 };
        void* psu[] = { &dw.ffn_up_shexp, &c.d_x_q8, &c.d_sh_u, &r_si, &nb, &zero_u32 };
        void* psw[] = { &c.d_sh_g, &c.d_sh_u, &c.d_sh_swi, &r_si };
        void* pqsi[] = { &c.d_sh_swi, &c.d_sh_swi_q8, &nbsi };
        void* psd[] = { &dw.ffn_down_shexp, &c.d_sh_swi_q8, &c.d_sh_out, &r_h, &nbsi, &zero_u32 };
        void* psga[] = { &c.d_post_norm, &dw.ffn_gate_inp_shexp, &c.d_sh_out, &d_res, &r_h };
        c.launch(c.fn_q8_gemv, (r_si + 7U) / 8U, 1, 32, 4, psg);
        c.launch(c.fn_q8_gemv, (r_si + 7U) / 8U, 1, 32, 4, psu);
        c.launch(c.fn_swiglu, (r_si + 255U) / 256U, 1, 256, 1, psw);
        c.launch(c.fn_quant_q8_1, (nbsi + 7U) / 8U, 1, 32, 8, pqsi);
        c.launch(c.fn_q8_gemv, (r_h + 7U) / 8U, 1, 32, 4, psd);
        c.launch(c.fn_sh_gate_add, 1, 1, 256, 1, psga);
    };

    auto enqueue_gpu_moe = [&](uint32_t l, uint64_t d_res) {
        auto& dw = dev_layers_[l];
        uint32_t r_h = H, inter = I, nbh = nb_h, nbi = nb_i, topk = K;
        uint64_t g_str = gate_exp_stride_bytes_, d_str = down_exp_stride_bytes_;
        void* pmgu[] = { &dw.ffn_gate_exps, &dw.ffn_up_exps, &c.d_topk_ids, &c.d_x_q8, &c.d_exp_swi, &inter, &nbh, &g_str };
        c.launch(c.fn_mxfp4_gate_up, (inter + 3U) / 4U, topk, 32, 4, pmgu);
        uint32_t nb_ki = topk * nbi;
        void* pqki[] = { &c.d_exp_swi, &c.d_exp_swi_q8, &nb_ki };
        c.launch(c.fn_quant_q8_1, (nb_ki + 7U) / 8U, 1, 32, 8, pqki);
        void* pmd[] = { &dw.ffn_down_exps, &c.d_topk_ids, &c.d_topk_w, &c.d_exp_swi_q8, &d_res, &r_h, &nbi, &topk, &d_str };
        c.launch(c.fn_mxfp4_down, (r_h + 7U) / 8U, 1, 32, 4, pmd);
    };

    auto enqueue_lm_head_argmax = [&](uint64_t d_final_x) {
        uint32_t dim = H;
        float eps = cfg_.rms_eps;
        void* p[] = { &d_final_x, &null_ptr, &c.d_output_norm, &null_ptr, &null_ptr, &c.d_x_q8, &dim, &eps };
        c.launch(c.fn_rmsnorm_quant, 1, 1, 256, 1, p);
        uint32_t nb = nb_h, r_v = V;
        void* pl[] = { &c.d_output_w, &c.d_x_q8, &c.d_logits, &r_v, &nb, &zero_u32 };
        c.launch(c.fn_q8_gemv, (r_v + 7U) / 8U, 1, 32, 4, pl);
        uint32_t cnt = 256U;
        void* pa1[] = { &c.d_logits, &r_v, &c.d_argmax_vals, &c.d_argmax_ids };
        void* pa2[] = { &c.d_argmax_vals, &c.d_argmax_ids, &cnt, &c.d_out_token };
        c.launch(c.fn_argmax1, 256, 1, 256, 1, pa1);
        c.launch(c.fn_argmax2, 1, 1, 32, 1, pa2);
    };

    // Capture CUDA Graphs once on first non-profiled call (works for BOTH full-GPU and SAEE prefix+LM-head!)
    if (!do_prof && !disable_graphs && !c.graphs_attempted && c.f_cuGraphLaunch) {
        c.graphs_attempted = true;
        uint32_t gpu_layer_end = 0;
        while (gpu_layer_end < cfg_.num_layers && !dev_layers_[gpu_layer_end].on_cpu_tier) ++gpu_layer_end;

        uint32_t pref = 0;
        while (pref < gpu_layer_end && dev_layers_[pref].experts_on_gpu) ++pref;
        c.prefix_gpu_layers = pref;

        uint64_t g_in = c.d_x, g_res = c.d_ffn_res;
        bool ok = true;
        if (pref > 0) {
            c.graph_prefix = c.capture_one([&]() {
                uint64_t cur = g_in, nxt = g_res;
                for (uint32_t l = 0; l < pref; ++l) {
                    enqueue_attn_norm_qkv(l, cur, nxt);
                    enqueue_post_norm_router(l, cur, nxt);
                    enqueue_shexp(l, nxt);
                    enqueue_gpu_moe(l, nxt);
                    std::swap(cur, nxt);
                }
            });
            ok = ok && (c.graph_prefix != nullptr);
            for (uint32_t l = 0; l < pref; ++l) std::swap(g_in, g_res);
        }
        c.d_prefix_out_x = g_in;

        c.graph_ovf_pre.assign(cfg_.num_layers, nullptr);
        c.graph_ovf_shexp.assign(cfg_.num_layers, nullptr);
        for (uint32_t l = pref; l < gpu_layer_end; ++l) {
            if (!dev_layers_[l].experts_on_gpu) {
                uint64_t cur = g_in, nxt = g_res;
                c.graph_ovf_pre[l] = c.capture_one([&]() {
                    enqueue_attn_norm_qkv(l, cur, nxt);
                    enqueue_post_norm_router(l, cur, nxt);
                });
                c.graph_ovf_shexp[l] = c.capture_one([&]() {
                    enqueue_shexp(l, nxt);
                });
                ok = ok && (c.graph_ovf_pre[l] != nullptr) && (c.graph_ovf_shexp[l] != nullptr);
            } else {
                ok = false;
            }
            std::swap(g_in, g_res);
        }

        const uint64_t d_final = (gpu_layer_end < cfg_.num_layers) ? c.d_x : g_in;
        c.graph_lm_head = c.capture_one([&]() {
            enqueue_lm_head_argmax(d_final);
        });
        ok = ok && (c.graph_lm_head != nullptr);

        if (ok) {
            c.graphs_ready = true;
        } else {
            c.destroy_graphs();
        }
    }

    uint64_t cur_x = c.d_x;
    uint64_t cur_res = c.d_ffn_res;
    float* h_pn = c.p_post_norm ? c.p_post_norm : h_post_norm_.data();
    uint32_t* h_ids = c.p_topk_ids ? c.p_topk_ids : h_topk_ids_.data();
    float* h_w = c.p_topk_w ? c.p_topk_w : h_topk_w_.data();
    float* h_mo = c.p_moe_out ? c.p_moe_out : h_moe_out_.data();

    uint32_t start_layer = 0;
    if (!do_prof && c.graphs_ready) {
        if (c.prefix_gpu_layers > 0) {
            c.f_cuGraphLaunch(c.graph_prefix, c.stream);
            for (uint32_t l = 0; l < c.prefix_gpu_layers; ++l) std::swap(cur_x, cur_res);
        }
        start_layer = c.prefix_gpu_layers;
    }

    bool spin_armed = false;
    bool transitioned_to_cpu = false;

    for (uint32_t l = start_layer; l < cfg_.num_layers; ++l) {
        const auto& hw = host_layers_[l];
        auto& dw = dev_layers_[l];

        if (dw.on_cpu_tier) {
            if (!transitioned_to_cpu) {
                float* h_x_xfer = c.p_x_in ? c.p_x_in : h_x_.data();
                c.f_cuMemcpyDtoHAsync(h_x_xfer, cur_x, H * sizeof(float), c.stream);
                c.f_cuStreamSynchronize(c.stream);
                if (h_x_xfer != h_x_.data()) std::memcpy(h_x_.data(), h_x_xfer, H * sizeof(float));
                if (!spin_armed) {
                    set_pool_spin_mode(true);
                    spin_armed = true;
                }
                transitioned_to_cpu = true;
            }
            compute_cpu_layer_step(l, pos, true);
            continue;
        }

        if (!do_prof && c.graphs_ready && !dw.experts_on_gpu) {
            c.f_cuGraphLaunch(c.graph_ovf_pre[l], c.stream);
            c.f_cuMemcpyDtoHAsync(h_pn, c.d_post_norm, H * sizeof(float), c.stream);
            c.f_cuMemcpyDtoHAsync(h_ids, c.d_topk_ids, K * sizeof(uint32_t), c.stream);
            c.f_cuMemcpyDtoHAsync(h_w, c.d_topk_w, K * sizeof(float), c.stream);
            c.f_cuStreamSynchronize(c.stream);

            // Optional ExpertSkipping (arXiv:2402.14800): drop secondary experts with w_k < ratio * w_0
            uint32_t sel_ids[32];
            float sel_w[32];
            size_t n_sel = 0;
            if (expert_skip_ratio_ > 0.0f && K > 0) {
                const float thresh = expert_skip_ratio_ * h_w[0];
                float wsum = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    if (k == 0 || h_w[k] >= thresh) {
                        sel_ids[n_sel] = h_ids[k];
                        sel_w[n_sel] = h_w[k];
                        wsum += h_w[k];
                        ++n_sel;
                    } else {
                        ++experts_skipped_;
                    }
                }
                const float inv_w = (wsum > 1e-12f) ? (1.0f / wsum) : 1.0f;
                for (size_t k = 0; k < n_sel; ++k) sel_w[k] *= inv_w;
            } else {
                for (uint32_t k = 0; k < K; ++k) {
                    sel_ids[k] = h_ids[k];
                    sel_w[k] = h_w[k];
                }
                n_sel = K;
            }

            // ExpertFlow + Predictive Weight Streaming + Elastic Confidence-Streak Management
            uint32_t miss_ids[32];
            float miss_w[32];
            uint32_t hit_slots_local[32];
            float hit_w_local[32];
            uint32_t* h_hs = c.p_hit_slots ? c.p_hit_slots : hit_slots_local;
            float* h_hw = c.p_hit_w ? c.p_hit_w : hit_w_local;
            uint32_t n_hit = 0;
            size_t n_miss = 0;
            if (exp_cache_cap_ > 0) {
                float sum_w = 0.0f;
                for (size_t k = 0; k < n_sel; ++k) sum_w += sel_w[k];
                float mean_w = (n_sel > 0) ? (sum_w / static_cast<float>(n_sel)) : 0.0f;
                if (n_sel >= 2 && sel_w[0] >= 1.6f * mean_w && sel_w[0] >= 0.22f) {
                    ++confidence_streak_;
                } else {
                    confidence_streak_ /= 2U;
                }
                if (confidence_streak_ >= 3U && elastic_expansions_ < max_elastic_slabs_) {
                    if (try_elastic_expand(32)) {
                        confidence_streak_ = 0;
                    }
                }

                for (size_t k = 0; k < n_sel; ++k) {
                    uint32_t eid = sel_ids[k];
                    exp_freq_[l][eid]++;
                    exp_cache_lookups_++;
                    int32_t slot = exp_slot_[l][eid];
                    if (slot >= 0) {
                        h_hs[n_hit] = static_cast<uint32_t>(slot);
                        h_hw[n_hit] = sel_w[k];
                        ++n_hit;
                        ++exp_cache_hits_;
                        if (exp_predicted_tag_[l][eid]) {
                            ++predictive_hits_;
                        }
                    } else {
                        miss_ids[n_miss] = eid;
                        miss_w[n_miss] = sel_w[k];
                        ++n_miss;
                    }
                }

                // Launch GPU shared expert FIRST so GPU executes while CPU computes prediction + misses!
            } else {
                for (size_t k = 0; k < n_sel; ++k) {
                    miss_ids[k] = sel_ids[k];
                    miss_w[k] = sel_w[k];
                }
                n_miss = n_sel;
            }

            c.f_cuGraphLaunch(c.graph_ovf_shexp[l], c.stream);
            if (exp_cache_cap_ > 0) {
                predict_next_horizon_experts(l, h_pn, 1);
            }
            if (n_hit > 0) {
                if (c.ev_copy_done && c.f_cuStreamWaitEvent) {
                    c.f_cuStreamWaitEvent(c.stream, c.ev_copy_done, 0U);
                }
                c.f_cuMemcpyHtoDAsync(c.d_hit_slots, h_hs, n_hit * sizeof(uint32_t), c.stream);
                c.f_cuMemcpyHtoDAsync(c.d_hit_w, h_hw, n_hit * sizeof(float), c.stream);
                uint32_t r_h = H, inter = I, nbh = nb_h, nbi = nb_i;
                uint64_t g_str = gate_exp_stride_bytes_, d_str = down_exp_stride_bytes_;
                void* pmgu[] = { &c.d_exp_cache_gate, &c.d_exp_cache_up, &c.d_hit_slots, &c.d_x_q8, &c.d_exp_swi, &inter, &nbh, &g_str };
                c.launch(c.fn_mxfp4_gate_up, (inter + 3U) / 4U, n_hit, 32, 4, pmgu);
                uint32_t nb_ki = n_hit * nbi;
                void* pqki[] = { &c.d_exp_swi, &c.d_exp_swi_q8, &nb_ki };
                c.launch(c.fn_quant_q8_1, (nb_ki + 7U) / 8U, 1, 32, 8, pqki);
                void* pmd[] = { &c.d_exp_cache_down, &c.d_hit_slots, &c.d_hit_w, &c.d_exp_swi_q8, &cur_res, &r_h, &nbi, &n_hit, &d_str };
                c.launch(c.fn_mxfp4_down, (r_h + 7U) / 8U, 1, 32, 4, pmd);
            }

            if (n_miss > 0) {
                if (!spin_armed) {
                    set_pool_spin_mode(true);
                    spin_armed = true;
                }
                compute_cpu_overflow_moe(l, h_pn, miss_ids, miss_w, n_miss, h_mo);
                c.f_cuMemcpyHtoDAsync(c.d_moe_cpu_out, h_mo, H * sizeof(float), c.stream);
                uint32_t r_h = H;
                void* padd[] = { &cur_res, &c.d_moe_cpu_out, &r_h };
                c.launch(c.fn_vec_add, (r_h + 255U) / 256U, 1, 256, 1, padd);
            }
            std::swap(cur_x, cur_res);
            continue;
        }

        auto tp0 = prof_sync();
        enqueue_attn_norm_qkv(l, cur_x, cur_res);
        auto tp1 = prof_sync();
        if (do_prof) {
            if (hw.is_recurrent) p_gdn += prof_ms(tp0, tp1);
            else p_gqa += prof_ms(tp0, tp1);
        }
        enqueue_post_norm_router(l, cur_x, cur_res);

        if (!dw.experts_on_gpu) {
            auto td0 = prof_sync();
            c.f_cuMemcpyDtoHAsync(h_pn, c.d_post_norm, H * sizeof(float), c.stream);
            c.f_cuMemcpyDtoHAsync(h_ids, c.d_topk_ids, K * sizeof(uint32_t), c.stream);
            c.f_cuMemcpyDtoHAsync(h_w, c.d_topk_w, K * sizeof(float), c.stream);
            c.f_cuStreamSynchronize(c.stream);
            auto td1 = std::chrono::high_resolution_clock::now();
            if (do_prof) p_cpu_d2h += prof_ms(td0, td1);

            enqueue_shexp(l, cur_res);

            auto tc0 = std::chrono::high_resolution_clock::now();
            if (!spin_armed) {
                set_pool_spin_mode(true);
                spin_armed = true;
            }
            compute_cpu_overflow_moe(l, h_pn, h_ids, h_w, K, h_mo);
            c.f_cuMemcpyHtoDAsync(c.d_moe_cpu_out, h_mo, H * sizeof(float), c.stream);
            uint32_t r_h = H;
            void* padd[] = { &cur_res, &c.d_moe_cpu_out, &r_h };
            c.launch(c.fn_vec_add, (r_h + 255U) / 256U, 1, 256, 1, padd);
            auto tc1 = prof_sync();
            if (do_prof) p_cpu_moe += prof_ms(tc0, tc1);
        } else {
            auto ts0 = prof_sync();
            enqueue_shexp(l, cur_res);
            auto ts1 = prof_sync();
            if (do_prof) p_shexp += prof_ms(ts0, ts1);
            enqueue_gpu_moe(l, cur_res);
            auto tm1 = prof_sync();
            if (do_prof) p_gpu_moe += prof_ms(ts1, tm1);
        }

        std::swap(cur_x, cur_res);
    }

    if (spin_armed) set_pool_spin_mode(false);

    if (transitioned_to_cpu) {
        if (!need_logits) {
            return 0;
        }
        float* h_x_xfer = c.p_x_in ? c.p_x_in : h_x_.data();
        if (h_x_xfer != h_x_.data()) std::memcpy(h_x_xfer, h_x_.data(), H * sizeof(float));
        cur_x = c.d_x;
        c.f_cuMemcpyHtoDAsync(cur_x, h_x_xfer, H * sizeof(float), c.stream);
    }

    if (!need_logits) {
        return 0;
    }

    // 3. Final RMSNorm + 248,320-row Q8_0 LM Head + GPU Argmax (only 4 bytes D2H on greedy!)
    auto tl0 = prof_sync();
    if (!download_logits && temperature <= 0.01f) {
        if (!do_prof && c.graphs_ready) {
            c.f_cuGraphLaunch(c.graph_lm_head, c.stream);
        } else {
            enqueue_lm_head_argmax(cur_x);
        }
        uint32_t best_local = 0;
        uint32_t* h_best = c.p_out_tok ? c.p_out_tok : &best_local;
        c.f_cuMemcpyDtoHAsync(h_best, c.d_out_token, sizeof(uint32_t), c.stream);
        c.f_cuStreamSynchronize(c.stream);
        if (do_prof) {
            p_lm = prof_ms(tl0, std::chrono::high_resolution_clock::now());
            std::cout << "[PROF tok pos=" << pos << "] gdn=" << p_gdn << "ms gqa=" << p_gqa
                      << "ms shexp=" << p_shexp << "ms gpu_moe=" << p_gpu_moe
                      << "ms cpu_d2h=" << p_cpu_d2h << "ms cpu_moe=" << p_cpu_moe
                      << "ms lm_head=" << p_lm << "ms" << std::endl;
        }
        return static_cast<int32_t>(*h_best);
    }

    {
        uint32_t dim = H;
        float eps = cfg_.rms_eps;
        void* p[] = { &cur_x, &null_ptr, &c.d_output_norm, &null_ptr, &null_ptr, &c.d_x_q8, &dim, &eps };
        c.launch(c.fn_rmsnorm_quant, 1, 1, 256, 1, p);
        uint32_t nb = nb_h, r_v = V;
        void* pl[] = { &c.d_output_w, &c.d_x_q8, &c.d_logits, &r_v, &nb, &zero_u32 };
        c.launch(c.fn_q8_gemv, (r_v + 7U) / 8U, 1, 32, 4, pl);
    }
    c.f_cuMemcpyDtoHAsync(last_logits_.data(), c.d_logits, V * sizeof(float), c.stream);
    c.f_cuStreamSynchronize(c.stream);
    return TransformerOps::sample_logits(last_logits_.data(), V, temperature);
}

int32_t Qwen35MoeEngine::forward_token_cpu(int32_t token_id, size_t pos, float temperature, bool need_logits) {
    const size_t H = cfg_.hidden_dim;
    const size_t SI = cfg_.shared_intermediate;
    const size_t E = cfg_.num_experts;
    const size_t K = cfg_.top_k;
    const size_t V = cfg_.vocab_size;
    const size_t conv_dim = static_cast<size_t>(cfg_.ssm_k_heads) * cfg_.ssm_state_size * 2U + cfg_.ssm_inner_size;
    const size_t val_dim = cfg_.ssm_inner_size;
    const size_t n_kh = cfg_.ssm_k_heads, n_vh = cfg_.ssm_v_heads, hk = cfg_.ssm_state_size;
    const size_t hv_dim = val_dim / n_vh;
    const size_t nh = cfg_.attn_heads, nkv = cfg_.attn_kv_heads, hd = cfg_.attn_head_dim;
    const size_t safe_pos = std::min<size_t>(pos, max_ctx_ - 1);

    size_t safe_tok = static_cast<size_t>(std::max<int32_t>(0, token_id)) % V;
    dequant_embd_row(host_token_embd_, dt_token_embd_, safe_tok, H, h_x_.data());

    std::vector<float> norm(H), attn_out(H), ffn_res(H), post_norm(H);
    std::vector<float> qkv(conv_dim), qkv_conv(conv_dim), z_gate(val_dim), beta_raw(n_vh), alpha_raw(n_vh), ssm_out(val_dim);
    std::vector<float> q_full(nh * hd * 2), k_buf(nkv * hd), v_buf(nkv * hd), q_normed(nh * hd), g_buf(nh * hd), attn_pre(nh * hd);
    std::vector<float> sh_g(SI), sh_u(SI), sh_swi(SI), sh_out(H), r_logits(E), probs(E);

    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const auto& hw = host_layers_[l];
        rms_norm_cpu(h_x_.data(), hw.attn_norm, norm.data(), H, cfg_.rms_eps);

        if (hw.is_recurrent) {
            cpu_gemv_dispatch(hw.attn_qkv, hw.dt_qkv, norm.data(), qkv.data(), conv_dim, H);
            cpu_gemv_dispatch(hw.attn_gate, hw.dt_gate, norm.data(), z_gate.data(), val_dim, H);
            cpu_gemv_dispatch(hw.ssm_beta, hw.dt_beta, norm.data(), beta_raw.data(), n_vh, H);
            cpu_gemv_dispatch(hw.ssm_alpha, hw.dt_alpha, norm.data(), alpha_raw.data(), n_vh, H);

            auto& ch = cpu_conv_hist_[l];
            for (size_t c = 0; c < conv_dim; ++c) {
                float* hp = ch.data() + c * 3;
                const float* wp = hw.ssm_conv1d + c * 4;
                float acc = hp[0] * wp[0] + hp[1] * wp[1] + hp[2] * wp[2] + qkv[c] * wp[3];
                hp[0] = hp[1]; hp[1] = hp[2]; hp[2] = qkv[c];
                qkv_conv[c] = silu_f32(acc);
            }

            std::vector<float> qn(n_kh * hk), kn(n_kh * hk);
            const float q_scale = 1.0f / std::sqrt(static_cast<float>(hk));
            for (size_t kh = 0; kh < n_kh; ++kh) {
                const float* qh = qkv_conv.data() + kh * hk;
                const float* khp = qkv_conv.data() + n_kh * hk + kh * hk;
                double sq = 0.0, sk = 0.0;
                for (size_t d = 0; d < hk; ++d) { sq += qh[d] * qh[d]; sk += khp[d] * khp[d]; }
                float iq = static_cast<float>(1.0 / std::sqrt(sq + 1e-6)) * q_scale;
                float ik = static_cast<float>(1.0 / std::sqrt(sk + 1e-6));
                for (size_t d = 0; d < hk; ++d) { qn[kh * hk + d] = qh[d] * iq; kn[kh * hk + d] = khp[d] * ik; }
            }

            const float* vt = qkv_conv.data() + 2 * n_kh * hk;
            for (size_t hv = 0; hv < n_vh; ++hv) {
                size_t kh = hv % n_kh;
                float beta = sigmoid_f32(beta_raw[hv]);
                float decay = std::exp(hw.ssm_a[hv] * softplus_f32(alpha_raw[hv] + hw.ssm_dt_bias[hv]));
                float* S = cpu_ssm_state_[l].data() + hv * hk * hv_dim;
                std::vector<float> kv_mem(hv_dim, 0.0f), delta(hv_dim, 0.0f), out_v(hv_dim, 0.0f);
                for (size_t i = 0; i < hk; ++i) {
                    float ki = kn[kh * hk + i];
                    for (size_t j = 0; j < hv_dim; ++j) {
                        S[i * hv_dim + j] *= decay;
                        kv_mem[j] += S[i * hv_dim + j] * ki;
                    }
                }
                for (size_t j = 0; j < hv_dim; ++j) delta[j] = (vt[hv * hv_dim + j] - kv_mem[j]) * beta;
                for (size_t i = 0; i < hk; ++i) {
                    float ki = kn[kh * hk + i], qi = qn[kh * hk + i];
                    for (size_t j = 0; j < hv_dim; ++j) {
                        S[i * hv_dim + j] += ki * delta[j];
                        out_v[j] += S[i * hv_dim + j] * qi;
                    }
                }
                double ss = 0.0;
                for (size_t j = 0; j < hv_dim; ++j) ss += out_v[j] * out_v[j];
                float ir = static_cast<float>(1.0 / std::sqrt(ss / hv_dim + cfg_.rms_eps));
                for (size_t j = 0; j < hv_dim; ++j) {
                    ssm_out[hv * hv_dim + j] = (out_v[j] * ir * hw.ssm_norm[j]) * silu_f32(z_gate[hv * hv_dim + j]);
                }
            }
            cpu_gemv_dispatch(hw.ssm_out, hw.dt_ssm_out, ssm_out.data(), attn_out.data(), H, val_dim);
        } else {
            cpu_gemv_dispatch(hw.attn_q, hw.dt_q, norm.data(), q_full.data(), nh * hd * 2, H);
            cpu_gemv_dispatch(hw.attn_k, hw.dt_k, norm.data(), k_buf.data(), nkv * hd, H);
            cpu_gemv_dispatch(hw.attn_v, hw.dt_v, norm.data(), v_buf.data(), nkv * hd, H);
            for (size_t h = 0; h < nh; ++h) {
                const float* qs = q_full.data() + h * hd * 2;
                rms_norm_cpu(qs, hw.attn_q_norm, q_normed.data() + h * hd, hd, cfg_.rms_eps);
                std::memcpy(g_buf.data() + h * hd, qs + hd, hd * sizeof(float));
            }
            apply_neox_partial_rope_cpu(q_normed.data(), nh, hd, cfg_.rope_dim, safe_pos, cfg_.rope_freq_base);
            for (size_t h = 0; h < nkv; ++h) {
                rms_norm_cpu(k_buf.data() + h * hd, hw.attn_k_norm, k_buf.data() + h * hd, hd, cfg_.rms_eps);
            }
            apply_neox_partial_rope_cpu(k_buf.data(), nkv, hd, cfg_.rope_dim, safe_pos, cfg_.rope_freq_base);
            for (size_t h = 0; h < nkv; ++h) {
                std::memcpy(cpu_k_cache_[l].data() + (h * max_ctx_ + safe_pos) * hd, k_buf.data() + h * hd, hd * sizeof(float));
                std::memcpy(cpu_v_cache_[l].data() + (h * max_ctx_ + safe_pos) * hd, v_buf.data() + h * hd, hd * sizeof(float));
            }
            float scale = 1.0f / std::sqrt(static_cast<float>(hd));
            size_t g_rep = nh / nkv;
            for (size_t h = 0; h < nh; ++h) {
                size_t kvh = h / g_rep;
                std::vector<float> scores(safe_pos + 1);
                float ms = -1e30f;
                for (size_t t = 0; t <= safe_pos; ++t) {
                    const float* kv = cpu_k_cache_[l].data() + (kvh * max_ctx_ + t) * hd;
                    double dot = 0.0;
                    for (size_t d = 0; d < hd; ++d) dot += q_normed[h * hd + d] * kv[d];
                    scores[t] = static_cast<float>(dot) * scale;
                    ms = std::max(ms, scores[t]);
                }
                double se = 0.0;
                for (size_t t = 0; t <= safe_pos; ++t) { scores[t] = std::exp(scores[t] - ms); se += scores[t]; }
                float is = static_cast<float>(1.0 / std::max(1e-12, se));
                float* oh = attn_pre.data() + h * hd;
                std::fill(oh, oh + hd, 0.0f);
                for (size_t t = 0; t <= safe_pos; ++t) {
                    float w = scores[t] * is;
                    const float* vv = cpu_v_cache_[l].data() + (kvh * max_ctx_ + t) * hd;
                    for (size_t d = 0; d < hd; ++d) oh[d] += w * vv[d];
                }
                for (size_t d = 0; d < hd; ++d) oh[d] *= sigmoid_f32(g_buf[h * hd + d]);
            }
            cpu_gemv_dispatch(hw.attn_output, hw.dt_attn_out, attn_pre.data(), attn_out.data(), H, nh * hd);
        }

        for (size_t i = 0; i < H; ++i) ffn_res[i] = h_x_[i] + attn_out[i];
        rms_norm_cpu(ffn_res.data(), hw.post_attn_norm, post_norm.data(), H, cfg_.rms_eps);

        cpu_gemv_dispatch(hw.ffn_gate_shexp, hw.dt_sh_g, post_norm.data(), sh_g.data(), SI, H);
        cpu_gemv_dispatch(hw.ffn_up_shexp, hw.dt_sh_u, post_norm.data(), sh_u.data(), SI, H);
        for (size_t i = 0; i < SI; ++i) sh_swi[i] = silu_f32(sh_g[i]) * sh_u[i];
        cpu_gemv_dispatch(hw.ffn_down_shexp, hw.dt_sh_d, sh_swi.data(), sh_out.data(), H, SI);
        double sh_dot = 0.0;
        for (size_t i = 0; i < H; ++i) sh_dot += post_norm[i] * hw.ffn_gate_inp_shexp[i];
        float sg = sigmoid_f32(static_cast<float>(sh_dot));
        for (size_t i = 0; i < H; ++i) ffn_res[i] += sg * sh_out[i];

        TransformerOps::matmul_vec(hw.ffn_gate_inp, post_norm.data(), r_logits.data(), E, H);
        float ml = *std::max_element(r_logits.begin(), r_logits.end());
        double se = 0.0;
        for (size_t e = 0; e < E; ++e) { probs[e] = std::exp(r_logits[e] - ml); se += probs[e]; }
        float is = static_cast<float>(1.0 / std::max(1e-12, se));
        for (size_t e = 0; e < E; ++e) probs[e] *= is;
        std::vector<uint32_t> ids(E);
        std::iota(ids.begin(), ids.end(), 0U);
        std::partial_sort(ids.begin(), ids.begin() + K, ids.end(), [&](uint32_t a, uint32_t b) {
            return (probs[a] != probs[b]) ? (probs[a] > probs[b]) : (a < b);
        });
        double st = 0.0;
        for (size_t k = 0; k < K; ++k) st += probs[ids[k]];
        float ist = static_cast<float>(1.0 / std::max(1e-12, st));
        for (size_t k = 0; k < K; ++k) { h_topk_ids_[k] = ids[k]; h_topk_w_[k] = probs[ids[k]] * ist; }

        compute_cpu_overflow_moe(l, post_norm.data(), h_topk_ids_.data(), h_topk_w_.data(), K, h_moe_out_.data());
        for (size_t i = 0; i < H; ++i) h_x_[i] = ffn_res[i] + h_moe_out_[i];
    }

    if (!need_logits) return 0;
    rms_norm_cpu(h_x_.data(), host_output_norm_, norm.data(), H, cfg_.rms_eps);
    cpu_gemv_dispatch(host_output_w_, dt_output_w_, norm.data(), last_logits_.data(), V, H);
    return TransformerOps::sample_logits(last_logits_.data(), V, temperature);
}

int32_t Qwen35MoeEngine::forward_token(
    int32_t token_id,
    size_t pos,
    float temperature,
    bool need_logits,
    bool download_logits
) {
    if (!valid_) return 0;
    if (cuda_active_) {
        return forward_token_cuda(token_id, pos, temperature, need_logits, download_logits);
    }
    return forward_token_cpu(token_id, pos, temperature, need_logits);
}

int32_t Qwen35MoeEngine::forward_prefill(
    const std::vector<int32_t>& prompt_tokens,
    float temperature,
    bool reset_first
) {
    if (!valid_ || prompt_tokens.empty()) return 0;
    if (reset_first) reset_state();
    int32_t out_tok = 0;
    for (size_t pos = 0; pos < prompt_tokens.size(); ++pos) {
        bool last = (pos + 1 == prompt_tokens.size());
        out_tok = forward_token(prompt_tokens[pos], pos, last ? temperature : 0.0f, last, false);
    }
    return out_tok;
}

int32_t Qwen35MoeEngine::generate_tokens(
    const std::vector<int32_t>& prompt_tokens,
    size_t max_new_tokens,
    float temperature,
    int32_t eos_token_id,
    std::vector<int32_t>& out_tokens,
    double* out_ttft_ms,
    double* out_mean_tpot_ms,
    double* out_prefill_tps,
    double* out_decode_tps,
    double* out_total_ms
) {
    out_tokens.clear();
    if (!valid_ || prompt_tokens.empty() || max_new_tokens == 0) return -1;
    reset_state();

    auto t0 = std::chrono::high_resolution_clock::now();
    int32_t cur_tok = forward_prefill(prompt_tokens, temperature, false);
    auto t_first = std::chrono::high_resolution_clock::now();

    out_tokens.push_back(cur_tok);
    size_t pos = prompt_tokens.size();
    while (out_tokens.size() < max_new_tokens && pos < max_ctx_) {
        if (eos_token_id >= 0 && cur_tok == eos_token_id) break;
        cur_tok = forward_token(cur_tok, pos++, temperature, true, false);
        out_tokens.push_back(cur_tok);
    }
    auto t_end = std::chrono::high_resolution_clock::now();

    // Fill empty slots or adapt hot-expert cache between turns (zero H2D inside decode loop!)
    if (exp_cache_cap_ > 0) {
        promote_hot_experts(exp_cache_used_ < exp_cache_cap_ ? (exp_cache_cap_ - exp_cache_used_) : 16);
        if (std::getenv("NEXUS_EXPERT_CACHE_STATS") != nullptr && exp_cache_lookups_ > 0) {
            double hr = 100.0 * static_cast<double>(exp_cache_hits_) / static_cast<double>(exp_cache_lookups_);
            std::cout << "[ExpertFlow] slots=" << exp_cache_used_ << "/" << exp_cache_cap_
                      << " hit_rate=" << hr << "% (" << exp_cache_hits_ << "/" << exp_cache_lookups_ << ")"
                      << (expert_skip_ratio_ > 0.0f ? (" skipped=" + std::to_string(experts_skipped_)) : "")
                      << std::endl;
        }
    }

    double ttft_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();
    double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_first).count();
    double total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
    size_t dec_steps = (out_tokens.size() > 1) ? (out_tokens.size() - 1) : 0;
    double mean_tpot = (dec_steps > 0) ? (decode_ms / static_cast<double>(dec_steps)) : 0.0;
    double prefill_tps = (ttft_ms > 0.0) ? (static_cast<double>(prompt_tokens.size()) * 1000.0 / ttft_ms) : 0.0;
    double decode_tps = (dec_steps > 0 && decode_ms > 0.0) ? (static_cast<double>(dec_steps) * 1000.0 / decode_ms) : 0.0;

    last_ttft_ms_ = ttft_ms;
    last_mean_tpot_ms_ = mean_tpot;
    last_decode_tps_ = decode_tps;

    if (out_ttft_ms) *out_ttft_ms = ttft_ms;
    if (out_mean_tpot_ms) *out_mean_tpot_ms = mean_tpot;
    if (out_prefill_tps) *out_prefill_tps = prefill_tps;
    if (out_decode_tps) *out_decode_tps = decode_tps;
    if (out_total_ms) *out_total_ms = total_ms;
    return static_cast<int32_t>(out_tokens.size());
}

bool Qwen35MoeEngine::eval_sequence_nll(
    const std::vector<int32_t>& tokens,
    double& out_total_nll,
    double& out_mean_nll,
    double& out_ppl,
    uint64_t& out_top1,
    uint64_t& out_top5,
    uint64_t& out_scored,
    double& out_eval_ms,
    std::vector<float>* out_last_logits
) {
    if (!valid_ || tokens.size() < 2) return false;
    reset_state();
    out_total_nll = 0.0;
    out_top1 = 0;
    out_top5 = 0;
    out_scored = 0;

    auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t pos = 0; pos + 1 < tokens.size() && pos < max_ctx_; ++pos) {
        forward_token(tokens[pos], pos, 0.0f, true, true);
        int32_t target = tokens[pos + 1];
        if (target < 0 || static_cast<size_t>(target) >= last_logits_.size()) return false;

        double max_l = static_cast<double>(last_logits_[0]);
        for (size_t i = 1; i < last_logits_.size(); ++i) {
            max_l = std::max(max_l, static_cast<double>(last_logits_[i]));
        }
        double sum_exp = 0.0;
        const float tval = last_logits_[static_cast<size_t>(target)];
        size_t higher = 0;
        for (size_t i = 0; i < last_logits_.size(); ++i) {
            sum_exp += std::exp(static_cast<double>(last_logits_[i]) - max_l);
            if (last_logits_[i] > tval) ++higher;
        }
        out_total_nll += (max_l + std::log(sum_exp > 0.0 ? sum_exp : 1e-12)) - static_cast<double>(tval);
        if (higher == 0) ++out_top1;
        if (higher < 5) ++out_top5;
        ++out_scored;

        if (pos + 2 == tokens.size() && out_last_logits) {
            *out_last_logits = last_logits_;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    out_eval_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out_mean_nll = (out_scored > 0) ? (out_total_nll / static_cast<double>(out_scored)) : 0.0;
    out_ppl = (out_scored > 0) ? std::exp(std::min(out_mean_nll, 50.0)) : 1.0;
    return true;
}

Qwen35MoeStats Qwen35MoeEngine::get_stats() const {
    Qwen35MoeStats s;
    s.valid = valid_;
    s.cuda_active = cuda_active_;
    s.backend_name = backend_name_;
    s.num_layers = cfg_.num_layers;
    s.gpu_moe_layers = gpu_moe_layers_;
    s.cpu_overflow_moe_layers = cpu_overflow_moe_layers_;
    s.streamed_nonexp_layers = streamed_nonexp_layers_;
    s.hot_expert_cache_slots = exp_cache_cap_;
    s.model_total_bytes = model_total_bytes_;
    s.vram_weights_bytes = vram_weights_bytes_;
    s.vram_state_bytes = vram_state_bytes_;
    s.vram_total_bytes = vram_total_bytes_;
    s.vram_free_after_load_bytes = vram_free_after_load_bytes_;
    if (model_total_bytes_ > 0 && (vram_weights_bytes_ + vram_state_bytes_) < model_total_bytes_) {
        s.vram_reduction_pct = 100.0 * (1.0 - static_cast<double>(vram_weights_bytes_ + vram_state_bytes_) / static_cast<double>(model_total_bytes_));
    }
    s.load_time_ms = load_time_ms_;
    s.last_ttft_ms = last_ttft_ms_;
    s.last_mean_tpot_ms = last_mean_tpot_ms_;
    s.last_decode_tps = last_decode_tps_;
    s.predictive_prefetches = predictive_prefetches_;
    s.predictive_hits = predictive_hits_;
    s.elastic_expansions = elastic_expansions_;
    s.pinned_dma_active = pinned_dma_active_ ? 1U : 0U;
    s.dual_stream_overlap_active = dual_stream_overlap_active_ ? 1U : 0U;
    return s;
}

void Qwen35MoeEngine::compute_cpu_layer_step(uint32_t l, size_t pos, bool /*already_spinning*/) {
    const auto& hw = host_layers_[l];
    const size_t H = cfg_.hidden_dim;
    const size_t I = cfg_.moe_intermediate;
    const size_t SI = cfg_.shared_intermediate;
    const size_t E = cfg_.num_experts;
    const size_t K = cfg_.top_k;
    const size_t nb_h = H / 32U;
    const size_t nb_si = SI / 32U;
    const size_t g_bpr = nb_h;
    const size_t d_bpr = I / 32U;
    const size_t conv_dim = static_cast<size_t>(cfg_.ssm_k_heads) * cfg_.ssm_state_size * 2U + cfg_.ssm_inner_size;
    const size_t val_dim = cfg_.ssm_inner_size;
    const size_t nb_val = val_dim / 32U;
    const size_t n_kh = cfg_.ssm_k_heads, n_vh = cfg_.ssm_v_heads, hk = cfg_.ssm_state_size;
    const size_t hv_dim = val_dim / n_vh;
    const size_t nh = cfg_.attn_heads, nkv = cfg_.attn_kv_heads, hd = cfg_.attn_head_dim;
    const size_t safe_pos = std::min<size_t>(pos, max_ctx_ - 1);

    float* norm = h_cpu_norm_.data();
    float* attn_out = h_cpu_attn_out_.data();
    float* ffn_res = h_cpu_ffn_res_.data();
    rms_norm_cpu(h_x_.data(), hw.attn_norm, norm, H, cfg_.rms_eps);

    if (hw.is_recurrent) {
        float* qkv = h_cpu_qkv_.data();
        float* qkv_conv = h_cpu_qkv_conv_.data();
        float* z_gate = h_cpu_z_gate_.data();
        float* beta_raw = h_cpu_beta_.data();
        float* alpha_raw = h_cpu_alpha_.data();
        const auto* w_qkv = static_cast<const BlockQ8_0*>(hw.attn_qkv);
        const auto* w_gate = static_cast<const BlockQ8_0*>(hw.attn_gate);
        const auto* w_beta = static_cast<const BlockQ8_0*>(hw.ssm_beta);
        const auto* w_alpha = static_cast<const BlockQ8_0*>(hw.ssm_alpha);

        // Merge 4 Q8_0 projections reading the SAME norm vector into 1 single barrier!
        const size_t total_proj = conv_dim + val_dim + n_vh + n_vh;
        parallel_for(total_proj, [&](size_t b, size_t e) {
            for (size_t idx = b; idx < e; ++idx) {
                if (idx < conv_dim) {
                    qkv[idx] = dot_q8_0_f32_row_inline(w_qkv + idx * nb_h, norm, nb_h);
                } else if (idx < conv_dim + val_dim) {
                    size_t r = idx - conv_dim;
                    z_gate[r] = dot_q8_0_f32_row_inline(w_gate + r * nb_h, norm, nb_h);
                } else if (idx < conv_dim + val_dim + n_vh) {
                    size_t r = idx - conv_dim - val_dim;
                    beta_raw[r] = dot_q8_0_f32_row_inline(w_beta + r * nb_h, norm, nb_h);
                } else {
                    size_t r = idx - conv_dim - val_dim - n_vh;
                    alpha_raw[r] = dot_q8_0_f32_row_inline(w_alpha + r * nb_h, norm, nb_h);
                }
            }
        });

        auto& ch = cpu_conv_hist_[l];
        for (size_t c = 0; c < conv_dim; ++c) {
            float* hp = ch.data() + c * 3;
            const float* wp = hw.ssm_conv1d + c * 4;
            float acc = hp[0] * wp[0] + hp[1] * wp[1] + hp[2] * wp[2] + qkv[c] * wp[3];
            hp[0] = hp[1]; hp[1] = hp[2]; hp[2] = qkv[c];
            qkv_conv[c] = silu_f32(acc);
        }

        float* qn = h_cpu_qn_.data();
        float* kn = h_cpu_kn_.data();
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(hk));
        for (size_t kh = 0; kh < n_kh; ++kh) {
            const float* qh = qkv_conv + kh * hk;
            const float* khp = qkv_conv + n_kh * hk + kh * hk;
            double sq = 0.0, sk = 0.0;
            for (size_t d = 0; d < hk; ++d) { sq += qh[d] * qh[d]; sk += khp[d] * khp[d]; }
            float iq = static_cast<float>(1.0 / std::sqrt(sq + 1e-6)) * q_scale;
            float ik = static_cast<float>(1.0 / std::sqrt(sk + 1e-6));
            for (size_t d = 0; d < hk; ++d) { qn[kh * hk + d] = qh[d] * iq; kn[kh * hk + d] = khp[d] * ik; }
        }

        const float* vt = qkv_conv + 2 * n_kh * hk;
        float* ssm_out = h_cpu_ssm_out_.data();
        parallel_for(n_vh, [&](size_t b, size_t e) {
            alignas(64) float kv_mem[256];
            alignas(64) float delta[256];
            alignas(64) float out_v[256];
            for (size_t hv = b; hv < e; ++hv) {
                size_t kh = hv % n_kh;
                float beta = sigmoid_f32(beta_raw[hv]);
                float decay = std::exp(hw.ssm_a[hv] * softplus_f32(alpha_raw[hv] + hw.ssm_dt_bias[hv]));
                float* S = cpu_ssm_state_[l].data() + hv * hk * hv_dim;
                std::fill(kv_mem, kv_mem + hv_dim, 0.0f);
                std::fill(out_v, out_v + hv_dim, 0.0f);

                const float* kn_h = kn + kh * hk;
                const float* qn_h = qn + kh * hk;
#if defined(__AVX512F__)
                const __m512 vdec = _mm512_set1_ps(decay);
                for (size_t i = 0; i < hk; ++i) {
                    const __m512 vki = _mm512_set1_ps(kn_h[i]);
                    float* s_row = S + i * hv_dim;
                    for (size_t j = 0; j < hv_dim; j += 16) {
                        __m512 vs = _mm512_mul_ps(_mm512_loadu_ps(s_row + j), vdec);
                        _mm512_storeu_ps(s_row + j, vs);
                        __m512 vkm = _mm512_loadu_ps(kv_mem + j);
                        _mm512_storeu_ps(kv_mem + j, _mm512_fmadd_ps(vs, vki, vkm));
                    }
                }
                for (size_t j = 0; j < hv_dim; ++j) delta[j] = (vt[hv * hv_dim + j] - kv_mem[j]) * beta;
                for (size_t i = 0; i < hk; ++i) {
                    const __m512 vki = _mm512_set1_ps(kn_h[i]);
                    const __m512 vqi = _mm512_set1_ps(qn_h[i]);
                    float* s_row = S + i * hv_dim;
                    for (size_t j = 0; j < hv_dim; j += 16) {
                        __m512 vs = _mm512_fmadd_ps(vki, _mm512_loadu_ps(delta + j), _mm512_loadu_ps(s_row + j));
                        _mm512_storeu_ps(s_row + j, vs);
                        __m512 vov = _mm512_loadu_ps(out_v + j);
                        _mm512_storeu_ps(out_v + j, _mm512_fmadd_ps(vs, vqi, vov));
                    }
                }
#else
                for (size_t i = 0; i < hk; ++i) {
                    float ki = kn_h[i];
                    for (size_t j = 0; j < hv_dim; ++j) {
                        S[i * hv_dim + j] *= decay;
                        kv_mem[j] += S[i * hv_dim + j] * ki;
                    }
                }
                for (size_t j = 0; j < hv_dim; ++j) delta[j] = (vt[hv * hv_dim + j] - kv_mem[j]) * beta;
                for (size_t i = 0; i < hk; ++i) {
                    float ki = kn_h[i], qi = qn_h[i];
                    for (size_t j = 0; j < hv_dim; ++j) {
                        S[i * hv_dim + j] += ki * delta[j];
                        out_v[j] += S[i * hv_dim + j] * qi;
                    }
                }
#endif
                double ss = 0.0;
                for (size_t j = 0; j < hv_dim; ++j) ss += out_v[j] * out_v[j];
                float ir = static_cast<float>(1.0 / std::sqrt(ss / hv_dim + cfg_.rms_eps));
                for (size_t j = 0; j < hv_dim; ++j) {
                    ssm_out[hv * hv_dim + j] = (out_v[j] * ir * hw.ssm_norm[j]) * silu_f32(z_gate[hv * hv_dim + j]);
                }
            }
        });

        const auto* w_out = static_cast<const BlockQ8_0*>(hw.ssm_out);
        parallel_for(H, [&](size_t b, size_t e) {
            for (size_t r = b; r < e; ++r) {
                attn_out[r] = dot_q8_0_f32_row_inline(w_out + r * nb_val, ssm_out, nb_val);
            }
        });
    } else {
        const size_t q_dim = nh * hd;
        const size_t kv_dim = nkv * hd;
        const size_t nb_q = q_dim / 32U;
        float* q_full = h_cpu_gqa_q_full_.data();
        float* k_buf = h_cpu_gqa_k_.data();
        float* v_buf = h_cpu_gqa_v_.data();
        float* q_normed = h_cpu_gqa_qn_.data();
        float* g_buf = h_cpu_gqa_gate_.data();
        float* attn_pre = h_cpu_gqa_pre_.data();
        const auto* w_q = static_cast<const BlockQ8_0*>(hw.attn_q);
        const auto* w_k = static_cast<const BlockQ8_0*>(hw.attn_k);
        const auto* w_v = static_cast<const BlockQ8_0*>(hw.attn_v);
        const size_t total_qkv = q_dim * 2U + kv_dim * 2U;
        parallel_for(total_qkv, [&](size_t b, size_t e) {
            for (size_t idx = b; idx < e; ++idx) {
                if (idx < q_dim * 2U) {
                    q_full[idx] = dot_q8_0_f32_row_inline(w_q + idx * nb_h, norm, nb_h);
                } else if (idx < q_dim * 2U + kv_dim) {
                    size_t r = idx - q_dim * 2U;
                    k_buf[r] = dot_q8_0_f32_row_inline(w_k + r * nb_h, norm, nb_h);
                } else {
                    size_t r = idx - q_dim * 2U - kv_dim;
                    v_buf[r] = dot_q8_0_f32_row_inline(w_v + r * nb_h, norm, nb_h);
                }
            }
        });
        for (size_t h = 0; h < nh; ++h) {
            const float* qs = q_full + h * hd * 2U;
            rms_norm_cpu(qs, hw.attn_q_norm, q_normed + h * hd, hd, cfg_.rms_eps);
            std::memcpy(g_buf + h * hd, qs + hd, hd * sizeof(float));
        }
        apply_neox_partial_rope_cpu(q_normed, nh, hd, cfg_.rope_dim, safe_pos, cfg_.rope_freq_base);
        for (size_t h = 0; h < nkv; ++h) {
            rms_norm_cpu(k_buf + h * hd, hw.attn_k_norm, k_buf + h * hd, hd, cfg_.rms_eps);
        }
        apply_neox_partial_rope_cpu(k_buf, nkv, hd, cfg_.rope_dim, safe_pos, cfg_.rope_freq_base);
        for (size_t h = 0; h < nkv; ++h) {
            std::memcpy(cpu_k_cache_[l].data() + (h * max_ctx_ + safe_pos) * hd, k_buf + h * hd, hd * sizeof(float));
            std::memcpy(cpu_v_cache_[l].data() + (h * max_ctx_ + safe_pos) * hd, v_buf + h * hd, hd * sizeof(float));
        }
        float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        size_t g_rep = nh / nkv;
        parallel_for(nh, [&](size_t b, size_t e) {
            std::vector<float> scores(safe_pos + 1);
            for (size_t h = b; h < e; ++h) {
                size_t kvh = h / g_rep;
                float ms = -1e30f;
                for (size_t t = 0; t <= safe_pos; ++t) {
                    const float* kv = cpu_k_cache_[l].data() + (kvh * max_ctx_ + t) * hd;
                    double dot = 0.0;
                    for (size_t d = 0; d < hd; ++d) dot += q_normed[h * hd + d] * kv[d];
                    scores[t] = static_cast<float>(dot) * scale;
                    ms = std::max(ms, scores[t]);
                }
                double se = 0.0;
                for (size_t t = 0; t <= safe_pos; ++t) { scores[t] = std::exp(scores[t] - ms); se += scores[t]; }
                float is = static_cast<float>(1.0 / std::max(1e-12, se));
                float* oh = attn_pre + h * hd;
                std::fill(oh, oh + hd, 0.0f);
                for (size_t t = 0; t <= safe_pos; ++t) {
                    float w = scores[t] * is;
                    const float* vv = cpu_v_cache_[l].data() + (kvh * max_ctx_ + t) * hd;
                    for (size_t d = 0; d < hd; ++d) oh[d] += w * vv[d];
                }
                for (size_t d = 0; d < hd; ++d) oh[d] *= sigmoid_f32(g_buf[h * hd + d]);
            }
        });
        const auto* w_ao = static_cast<const BlockQ8_0*>(hw.attn_output);
        parallel_for(H, [&](size_t b, size_t e) {
            for (size_t r = b; r < e; ++r) {
                attn_out[r] = dot_q8_0_f32_row_inline(w_ao + r * nb_q, attn_pre, nb_q);
            }
        });
    }

    for (size_t i = 0; i < H; ++i) ffn_res[i] = h_x_[i] + attn_out[i];
    float* post_norm = h_post_norm_.data();
    rms_norm_cpu(ffn_res, hw.post_attn_norm, post_norm, H, cfg_.rms_eps);

    // Merge fused shared-expert gate+up (SI) + MoE router (E) into 1 barrier!
    float* sh_swi = h_cpu_sh_swi_.data();
    float* r_logits = h_cpu_r_logits_.data();
    const auto* w_sg = static_cast<const BlockQ8_0*>(hw.ffn_gate_shexp);
    const auto* w_su = static_cast<const BlockQ8_0*>(hw.ffn_up_shexp);
    parallel_for(SI + E, [&](size_t b, size_t e) {
        for (size_t idx = b; idx < e; ++idx) {
            if (idx < SI) {
                float gv = 0.0f, uv = 0.0f;
                dot_q8_0_gate_up_row_inline(w_sg + idx * nb_h, w_su + idx * nb_h, post_norm, nb_h, gv, uv);
                sh_swi[idx] = silu_f32(gv) * uv;
            } else {
                size_t r = idx - SI;
                const float* wr = hw.ffn_gate_inp + r * H;
                double acc = 0.0;
                for (size_t c = 0; c < H; ++c) acc += wr[c] * post_norm[c];
                r_logits[r] = static_cast<float>(acc);
            }
        }
    });

    // Top-K softmax + optional ExpertSkipping
    float* probs = h_cpu_probs_.data();
    float ml = r_logits[0];
    for (size_t e = 1; e < E; ++e) ml = std::max(ml, r_logits[e]);
    double se = 0.0;
    for (size_t e = 0; e < E; ++e) { probs[e] = std::exp(r_logits[e] - ml); se += probs[e]; }
    float is = static_cast<float>(1.0 / std::max(1e-12, se));
    for (size_t e = 0; e < E; ++e) probs[e] *= is;

    uint32_t ids[256];
    std::iota(ids, ids + E, 0U);
    std::partial_sort(ids, ids + K, ids + E, [&](uint32_t a, uint32_t b) {
        return (probs[a] != probs[b]) ? (probs[a] > probs[b]) : (a < b);
    });
    double st = 0.0;
    for (size_t k = 0; k < K; ++k) st += probs[ids[k]];
    float ist = static_cast<float>(1.0 / std::max(1e-12, st));
    size_t n_sel = 0;
    if (expert_skip_ratio_ > 0.0f && K > 0) {
        const float w0 = probs[ids[0]] * ist;
        const float thresh = expert_skip_ratio_ * w0;
        float wsum = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            float wk = probs[ids[k]] * ist;
            if (k == 0 || wk >= thresh) {
                h_topk_ids_[n_sel] = ids[k];
                h_topk_w_[n_sel] = wk;
                wsum += wk;
                ++n_sel;
            } else {
                ++experts_skipped_;
            }
        }
        float inv_w = (wsum > 1e-12f) ? (1.0f / wsum) : 1.0f;
        for (size_t k = 0; k < n_sel; ++k) h_topk_w_[k] *= inv_w;
    } else {
        for (size_t k = 0; k < K; ++k) {
            h_topk_ids_[k] = ids[k];
            h_topk_w_[k] = probs[ids[k]] * ist;
        }
        n_sel = K;
    }

    double sh_dot = 0.0;
    for (size_t i = 0; i < H; ++i) sh_dot += post_norm[i] * hw.ffn_gate_inp_shexp[i];
    float sg = sigmoid_f32(static_cast<float>(sh_dot));

    // Merge shared-expert down (H) + MoE routed gate+up (n_sel * I) into 1 single barrier!
    float* sh_out = h_cpu_sh_out_.data();
    float* swi_all = h_swi_all_.data();
    const auto* w_sd = static_cast<const BlockQ8_0*>(hw.ffn_down_shexp);
    parallel_for(H + n_sel * I, [&](size_t b, size_t e) {
        for (size_t idx = b; idx < e; ++idx) {
            if (idx < H) {
                sh_out[idx] = dot_q8_0_f32_row_inline(w_sd + idx * nb_si, sh_swi, nb_si);
            } else {
                size_t m = idx - H;
                size_t k = m / I;
                size_t r = m % I;
                uint32_t eid = h_topk_ids_[k];
                const auto* g_row = reinterpret_cast<const BlockMXFP4*>(hw.ffn_gate_exps + static_cast<size_t>(eid) * gate_exp_stride_bytes_) + r * g_bpr;
                const auto* u_row = reinterpret_cast<const BlockMXFP4*>(hw.ffn_up_exps + static_cast<size_t>(eid) * gate_exp_stride_bytes_) + r * g_bpr;
                float gv = 0.0f, uv = 0.0f;
                dot_mxfp4_gate_up_row_inline(g_row, u_row, post_norm, g_bpr, gv, uv);
                swi_all[m] = silu_f32(gv) * uv;
            }
        }
    });

    // Fused MoE down + residual + shared expert output straight into h_x_
    parallel_for(H, [&](size_t b, size_t e) {
        for (size_t r = b; r < e; ++r) {
            float acc = ffn_res[r] + sg * sh_out[r];
            for (size_t k = 0; k < n_sel; ++k) {
                uint32_t eid = h_topk_ids_[k];
                const auto* d_row = reinterpret_cast<const BlockMXFP4*>(hw.ffn_down_exps + static_cast<size_t>(eid) * down_exp_stride_bytes_) + r * d_bpr;
                acc += h_topk_w_[k] * dot_mxfp4_f32_row_inline(d_row, swi_all + k * I, d_bpr);
            }
            h_x_[r] = acc;
        }
    });
}

} // namespace nexus
