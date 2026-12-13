/*
 * Red Panda License v1.0 (December 2026)
 * Copyright (c) 2026 Mayank (GitHub: mayankreseracher)
 * All rights reserved.
 *
 * Source-available license. See LICENSE at the repository root for full
 * terms, including restrictions on use in Restricted Regions.
 */

#include "cdna3_fused_ops.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace nexus::cdna3 {

// ============================================================================
// Vector load/store & reduction helpers
// ============================================================================

static __device__ __forceinline__ uint4 load128(const __hip_bfloat16* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

static __device__ __forceinline__ void store128(__hip_bfloat16* ptr, uint4 val) {
    *reinterpret_cast<uint4*>(ptr) = val;
}

static __device__ __forceinline__ float block_reduce_sum(float val, float* lds_sum) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int wsize = 64;  // CDNA3 wavefront width
    const int lane = tid % wsize;
    const int warp = tid / wsize;
    const int num_warps = (bdim + wsize - 1) / wsize;

    float warp_sum = val;
    for (int offset = wsize / 2; offset > 0; offset >>= 1) {
        warp_sum += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, warp_sum, offset, wsize);
    }

    if (lane == 0) {
        lds_sum[warp] = warp_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < num_warps; ++w) {
            total += lds_sum[w];
        }
        lds_sum[0] = total;
    }
    __syncthreads();

    return lds_sum[0];
}

// ============================================================================
// RMSNorm (one block per row of hidden_dim)
// y = weight * x / sqrt(mean(x^2) + eps)
// ============================================================================

__global__ void rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ y,
    int num_elements, int hidden_dim,
    float eps
) {
    extern __shared__ float lds_sum[];
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const int num_rows = num_elements / hidden_dim;
    if (row >= num_rows || hidden_dim <= 0) return;

    const int row_offset = row * hidden_dim;
    const __hip_bfloat16* x_row = x + row_offset;
    __hip_bfloat16* y_row = y + row_offset;

    // Pass 1: sum of squares across row
    float thread_sum = 0.0f;
    for (int i = tid; i < hidden_dim; i += static_cast<int>(blockDim.x)) {
        float v = __bfloat162float(x_row[i]);
        thread_sum += v * v;
    }

    float total_sum = block_reduce_sum(thread_sum, lds_sum);
    float rms = rsqrtf(total_sum / static_cast<float>(hidden_dim) + eps);

    // Pass 2: normalize and scale
    for (int i = tid; i < hidden_dim; i += static_cast<int>(blockDim.x)) {
        float v = __bfloat162float(x_row[i]);
        float w = __bfloat162float(weight[i]);
        y_row[i] = __float2bfloat16(v * rms * w);
    }
}

// ============================================================================
// Fused RMSNorm + residual (one block per row): y = rmsnorm(x) + residual
// ============================================================================

__global__ void rmsnorm_residual_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ residual,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ y,
    int num_elements, int hidden_dim,
    float eps
) {
    extern __shared__ float lds_sum[];
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const int num_rows = num_elements / hidden_dim;
    if (row >= num_rows || hidden_dim <= 0) return;

    const int row_offset = row * hidden_dim;
    const __hip_bfloat16* x_row = x + row_offset;
    const __hip_bfloat16* r_row = residual + row_offset;
    __hip_bfloat16* y_row = y + row_offset;

    float thread_sum = 0.0f;
    for (int i = tid; i < hidden_dim; i += static_cast<int>(blockDim.x)) {
        float v = __bfloat162float(x_row[i]);
        thread_sum += v * v;
    }

    float total_sum = block_reduce_sum(thread_sum, lds_sum);
    float rms = rsqrtf(total_sum / static_cast<float>(hidden_dim) + eps);

    for (int i = tid; i < hidden_dim; i += static_cast<int>(blockDim.x)) {
        float v = __bfloat162float(x_row[i]);
        float r = __bfloat162float(r_row[i]);
        float w = __bfloat162float(weight[i]);
        y_row[i] = __float2bfloat16(v * rms * w + r);
    }
}

// ============================================================================
// RoPE (Rotary Position Embedding)
// Grid covers pairs directly: total_pairs = num_tokens * num_heads * (head_dim / 2)
// ============================================================================

__global__ void rope_kernel(
    __hip_bfloat16* __restrict__ x,
    int num_tokens, int num_heads, int head_dim,
    float theta_base, int max_seq_len
) {
    const int pair_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int half_dim = head_dim / 2;
    const int total_pairs = num_tokens * num_heads * half_dim;
    if (pair_idx >= total_pairs) return;

    const int token_idx = pair_idx / (num_heads * half_dim);
    const int rem = pair_idx % (num_heads * half_dim);
    const int head_idx = rem / half_dim;
    const int i = rem % half_dim;

    const int pos = (max_seq_len > 0 && token_idx >= max_seq_len) ? (max_seq_len - 1) : token_idx;
    const float freq = powf(theta_base, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    const float angle = static_cast<float>(pos) * freq;

    const float cos_a = cosf(angle);
    const float sin_a = sinf(angle);

    const int even_idx = token_idx * num_heads * head_dim + head_idx * head_dim + i * 2;
    const int odd_idx = even_idx + 1;

    const float x_even = __bfloat162float(x[even_idx]);
    const float x_odd = __bfloat162float(x[odd_idx]);

    x[even_idx] = __float2bfloat16(x_even * cos_a - x_odd * sin_a);
    x[odd_idx]  = __float2bfloat16(x_even * sin_a + x_odd * cos_a);
}

// ============================================================================
// Fused RoPE + residual: x = rope(x) + residual
// ============================================================================

__global__ void rope_residual_kernel(
    __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ residual,
    int num_tokens, int num_heads, int head_dim,
    float theta_base, int max_seq_len
) {
    const int pair_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int half_dim = head_dim / 2;
    const int total_pairs = num_tokens * num_heads * half_dim;
    if (pair_idx >= total_pairs) return;

    const int token_idx = pair_idx / (num_heads * half_dim);
    const int rem = pair_idx % (num_heads * half_dim);
    const int head_idx = rem / half_dim;
    const int i = rem % half_dim;

    const int pos = (max_seq_len > 0 && token_idx >= max_seq_len) ? (max_seq_len - 1) : token_idx;
    const float freq = powf(theta_base, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    const float angle = static_cast<float>(pos) * freq;

    const float cos_a = cosf(angle);
    const float sin_a = sinf(angle);

    const int even_idx = token_idx * num_heads * head_dim + head_idx * head_dim + i * 2;
    const int odd_idx = even_idx + 1;

    const float x_even = __bfloat162float(x[even_idx]);
    const float x_odd = __bfloat162float(x[odd_idx]);

    const float x_even_rot = x_even * cos_a - x_odd * sin_a;
    const float x_odd_rot = x_even * sin_a + x_odd * cos_a;

    const float r_even = __bfloat162float(residual[even_idx]);
    const float r_odd = __bfloat162float(residual[odd_idx]);

    x[even_idx] = __float2bfloat16(x_even_rot + r_even);
    x[odd_idx]  = __float2bfloat16(x_odd_rot + r_odd);
}

// ============================================================================
// Residual add: y = x + residual (128-bit aligned vector path + tail safe)
// ============================================================================

__global__ void residual_add_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ residual,
    __hip_bfloat16* __restrict__ y,
    int num_elements
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int stride = static_cast<int>(blockDim.x * gridDim.x);

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(x) |
          reinterpret_cast<uintptr_t>(residual) |
          reinterpret_cast<uintptr_t>(y)) & 0xFu) == 0u;

    if (aligned16) {
        const int vec_limit = (num_elements / 8) * 8;
        for (int base = (bid * static_cast<int>(blockDim.x) + tid) * 8;
             base < vec_limit;
             base += stride * 8) {
            uint4 x_vec = load128(x + base);
            uint4 r_vec = load128(residual + base);

            const __hip_bfloat16* x_elems = reinterpret_cast<const __hip_bfloat16*>(&x_vec);
            const __hip_bfloat16* r_elems = reinterpret_cast<const __hip_bfloat16*>(&r_vec);
            __hip_bfloat16 out_elems[8];

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = __bfloat162float(x_elems[i]);
                float r = __bfloat162float(r_elems[i]);
                out_elems[i] = __float2bfloat16(v + r);
            }

            store128(y + base, *reinterpret_cast<const uint4*>(out_elems));
        }

        // Tail elements (< 8)
        for (int idx = vec_limit + bid * static_cast<int>(blockDim.x) + tid;
             idx < num_elements;
             idx += stride) {
            y[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(residual[idx]));
        }
    } else {
        for (int idx = bid * static_cast<int>(blockDim.x) + tid;
             idx < num_elements;
             idx += stride) {
            y[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(residual[idx]));
        }
    }
}

// ============================================================================
// Sampling: greedy + top-k + top-p + temperature (vocab-size agnostic)
// ============================================================================

__global__ void sampling_kernel(
    const float* __restrict__ logits,
    int* __restrict__ sampled_tokens,
    int num_tokens, int vocab_size,
    float temperature, float top_p, int top_k,
    unsigned int* __restrict__ rng_state
) {
    const int token_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (token_idx >= num_tokens || vocab_size <= 0) return;

    const float* token_logits = logits + token_idx * vocab_size;

    // Greedy argmax when temperature <= 0 or top_k == 1
    if (temperature <= 0.0f || top_k == 1) {
        int best_idx = 0;
        float best_val = token_logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (token_logits[i] > best_val) {
                best_val = token_logits[i];
                best_idx = i;
            }
        }
        sampled_tokens[token_idx] = best_idx;
        return;
    }

    const float inv_temp = 1.0f / temperature;

    // Pass 1: numerical stability max
    float max_scaled = token_logits[0] * inv_temp;
    for (int i = 1; i < vocab_size; ++i) {
        max_scaled = fmaxf(max_scaled, token_logits[i] * inv_temp);
    }

    // Pass 2: normalization denominator
    float sum_exp = 0.0f;
    float max_exp = 0.0f;
    for (int i = 0; i < vocab_size; ++i) {
        float e = expf(token_logits[i] * inv_temp - max_scaled);
        sum_exp += e;
        if (e > max_exp) max_exp = e;
    }
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 1.0f;

    // Determine probability threshold cutoff from top_k / top_p without large stack arrays
    float cutoff = 0.0f;
    float max_prob = max_exp * inv_sum;

    if (top_k > 0 && top_k < vocab_size) {
        // Binary search probability threshold giving >= top_k candidates
        float lo = 0.0f;
        float hi = max_prob;
        for (int it = 0; it < 28; ++it) {
            float mid = 0.5f * (lo + hi);
            int count = 0;
            for (int i = 0; i < vocab_size; ++i) {
                float p = expf(token_logits[i] * inv_temp - max_scaled) * inv_sum;
                if (p >= mid) ++count;
            }
            if (count >= top_k) lo = mid;
            else hi = mid;
        }
        cutoff = lo;
    }

    if (top_p > 0.0f && top_p < 1.0f) {
        // Refine cutoff to smallest threshold retaining >= top_p mass among top-k eligible tokens
        float lo = cutoff;
        float hi = max_prob;
        for (int it = 0; it < 28; ++it) {
            float mid = 0.5f * (lo + hi);
            float mass = 0.0f;
            for (int i = 0; i < vocab_size; ++i) {
                float p = expf(token_logits[i] * inv_temp - max_scaled) * inv_sum;
                if (p >= mid) mass += p;
            }
            if (mass >= top_p) lo = mid;
            else hi = mid;
        }
        cutoff = fmaxf(cutoff, lo);
    }

    // Compute kept mass and sample with xorshift32
    float kept_mass = 0.0f;
    int highest_idx = 0;
    float highest_prob = -1.0f;
    for (int i = 0; i < vocab_size; ++i) {
        float p = expf(token_logits[i] * inv_temp - max_scaled) * inv_sum;
        if (p > highest_prob) {
            highest_prob = p;
            highest_idx = i;
        }
        if (p >= cutoff) {
            kept_mass += p;
        }
    }

    unsigned int state = rng_state ? rng_state[token_idx] : static_cast<unsigned int>(token_idx + 1u);
    if (state == 0u) state = 0x6D2B79F5u;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    if (rng_state) rng_state[token_idx] = state;

    const float u = static_cast<float>(state & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    const float target = u * kept_mass;

    float cum = 0.0f;
    int sampled = highest_idx;
    for (int i = 0; i < vocab_size; ++i) {
        float p = expf(token_logits[i] * inv_temp - max_scaled) * inv_sum;
        if (p >= cutoff) {
            cum += p;
            if (cum >= target) {
                sampled = i;
                break;
            }
        }
    }
    sampled_tokens[token_idx] = sampled;
}

// ============================================================================
// Host launchers
// ============================================================================

hipError_t launch_rmsnorm(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, __hip_bfloat16* y,
    int num_elements, int hidden_dim, float eps, hipStream_t stream
) {
    if (!x || !weight || !y || num_elements <= 0 || hidden_dim <= 0 ||
        (num_elements % hidden_dim) != 0) {
        return hipErrorInvalidValue;
    }

    const int block_size = 256;
    const int num_rows = num_elements / hidden_dim;
    const size_t lds_bytes = 64 * sizeof(float);

    hipLaunchKernelGGL(
        rmsnorm_kernel, dim3(num_rows), dim3(block_size),
        lds_bytes, stream, x, weight, y, num_elements, hidden_dim, eps
    );
    return hipGetLastError();
}

hipError_t launch_rmsnorm_residual(
    const __hip_bfloat16* x, const __hip_bfloat16* residual,
    const __hip_bfloat16* weight, __hip_bfloat16* y,
    int num_elements, int hidden_dim, float eps, hipStream_t stream
) {
    if (!x || !residual || !weight || !y || num_elements <= 0 || hidden_dim <= 0 ||
        (num_elements % hidden_dim) != 0) {
        return hipErrorInvalidValue;
    }

    const int block_size = 256;
    const int num_rows = num_elements / hidden_dim;
    const size_t lds_bytes = 64 * sizeof(float);

    hipLaunchKernelGGL(
        rmsnorm_residual_kernel, dim3(num_rows), dim3(block_size),
        lds_bytes, stream, x, residual, weight, y,
        num_elements, hidden_dim, eps
    );
    return hipGetLastError();
}

hipError_t launch_rope(
    __hip_bfloat16* x, int num_tokens, int num_heads, int head_dim,
    float theta_base, int max_seq_len, hipStream_t stream
) {
    if (!x || num_tokens <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) {
        return hipErrorInvalidValue;
    }

    const int total_pairs = num_tokens * num_heads * (head_dim / 2);
    const int block_size = 256;
    const int grid = (total_pairs + block_size - 1) / block_size;

    hipLaunchKernelGGL(
        rope_kernel, dim3(grid), dim3(block_size),
        0, stream, x, num_tokens, num_heads, head_dim,
        theta_base, max_seq_len
    );
    return hipGetLastError();
}

hipError_t launch_rope_residual(
    __hip_bfloat16* x, const __hip_bfloat16* residual,
    int num_tokens, int num_heads, int head_dim,
    float theta_base, int max_seq_len, hipStream_t stream
) {
    if (!x || !residual || num_tokens <= 0 || num_heads <= 0 ||
        head_dim <= 0 || (head_dim % 2) != 0) {
        return hipErrorInvalidValue;
    }

    const int total_pairs = num_tokens * num_heads * (head_dim / 2);
    const int block_size = 256;
    const int grid = (total_pairs + block_size - 1) / block_size;

    hipLaunchKernelGGL(
        rope_residual_kernel, dim3(grid), dim3(block_size),
        0, stream, x, residual, num_tokens, num_heads, head_dim,
        theta_base, max_seq_len
    );
    return hipGetLastError();
}

hipError_t launch_residual_add(
    const __hip_bfloat16* x, const __hip_bfloat16* residual, __hip_bfloat16* y,
    int num_elements, hipStream_t stream
) {
    if (!x || !residual || !y || num_elements <= 0) {
        return hipErrorInvalidValue;
    }

    const int block_size = 256;
    const int vec_count = (num_elements + 7) / 8;
    const int grid = (vec_count + block_size - 1) / block_size;

    hipLaunchKernelGGL(
        residual_add_kernel, dim3(grid), dim3(block_size),
        0, stream, x, residual, y, num_elements
    );
    return hipGetLastError();
}

hipError_t launch_sampling(
    const float* logits, int* sampled_tokens,
    int num_tokens, int vocab_size,
    float temperature, float top_p, int top_k,
    unsigned int* rng_state, hipStream_t stream
) {
    if (!logits || !sampled_tokens || num_tokens <= 0 || vocab_size <= 0) {
        return hipErrorInvalidValue;
    }

    const int block_size = 256;
    const int grid = (num_tokens + block_size - 1) / block_size;

    hipLaunchKernelGGL(
        sampling_kernel, dim3(grid), dim3(block_size),
        0, stream,
        logits, sampled_tokens, num_tokens, vocab_size,
        temperature, top_p, top_k, rng_state
    );
    return hipGetLastError();
}

} // namespace nexus::cdna3
