/*
 * Red Panda License v1.0 (December 2026)
 * Copyright (c) 2026 Mayank (GitHub: mayankreseracher)
 * All rights reserved.
 *
 * Source-available license. See LICENSE at the repository root for full
 * terms, including restrictions on use in Restricted Regions.
 */

#include "cdna3_flash_attn.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>

namespace nexus::cdna3 {

static constexpr int FA_THREADS_PER_Q_ROW = FA_BLOCK_SIZE / FA_BLOCK_M;  // 16
static constexpr int FA_MAX_HEAD_DIM = 512;
static constexpr int FA_MAX_ACC_SLOTS = FA_MAX_HEAD_DIM / FA_THREADS_PER_Q_ROW;  // 32
static constexpr int FA_DECODE_MAX_SLOTS = FA_MAX_HEAD_DIM / FA_WARP_SIZE;      // 8

// ============================================================================
// DPP lane exchange helpers (CDNA3 ds_permute / ds_swizzle)
// ============================================================================

template <typename T>
__device__ __forceinline__ T dpp_row_swap(T val, int src_lane, uint64_t mask = DPP_MASK_FULL) {
    return __shfl_sync(mask, val, src_lane, FA_WARP_SIZE);
}

template <typename T>
__device__ __forceinline__ T dpp_broadcast(T val, int src_lane, uint64_t mask = DPP_MASK_FULL) {
    return __shfl_sync(mask, val, src_lane, FA_WARP_SIZE);
}

__device__ __forceinline__ float warp_reduce_sum(float val, uint64_t mask = DPP_MASK_FULL) {
    for (int offset = FA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(mask, val, offset, FA_WARP_SIZE);
    }
    return val;
}

__device__ __forceinline__ float subwarp16_reduce_sum(float val, uint64_t mask = DPP_MASK_FULL) {
    for (int offset = FA_THREADS_PER_Q_ROW / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(mask, val, offset, FA_WARP_SIZE);
    }
    return val;
}

// ============================================================================
// Flash Attention forward (prefill)
// Grid: (ceil(total_q / FA_BLOCK_M), num_heads, 1)
// Block: 256 threads = 16 Q-row groups x 16 lanes per Q-row
// ============================================================================

__global__ void flash_attn_forward_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ K,
    const __hip_bfloat16* __restrict__ V,
    __hip_bfloat16* __restrict__ Out,
    int total_q, int total_k, int num_heads, int head_dim,
    float scale
) {
    extern __shared__ float lds_buf[];
    float* lds_Q = lds_buf;                                      // [FA_BLOCK_M][FA_BLOCK_HEAD_DIM]
    float* lds_K = lds_Q + FA_BLOCK_M * FA_BLOCK_HEAD_DIM;       // [FA_BLOCK_N][FA_BLOCK_HEAD_DIM]
    float* lds_V = lds_K + FA_BLOCK_N * FA_BLOCK_HEAD_DIM;       // [FA_BLOCK_N][FA_BLOCK_HEAD_DIM]

    const int tid = static_cast<int>(threadIdx.x);
    const int q_local_row = tid / FA_THREADS_PER_Q_ROW;          // 0..15
    const int lane16 = tid % FA_THREADS_PER_Q_ROW;               // 0..15

    const int q_start = static_cast<int>(blockIdx.x) * FA_BLOCK_M;
    const int head_idx = static_cast<int>(blockIdx.y);
    const int q_abs_row = q_start + q_local_row;

    if (q_start >= total_q || head_idx >= num_heads || head_dim <= 0 || head_dim > FA_MAX_HEAD_DIM) {
        return;
    }

    float m_prev = -INFINITY;
    float l_prev = 0.0f;
    float acc[FA_MAX_ACC_SLOTS];
    for (int s = 0; s < FA_MAX_ACC_SLOTS; ++s) {
        acc[s] = 0.0f;
    }

    const int kv_blocks = (total_k + FA_BLOCK_N - 1) / FA_BLOCK_N;
    const int num_hd_chunks = (head_dim + FA_BLOCK_HEAD_DIM - 1) / FA_BLOCK_HEAD_DIM;

    for (int kv_blk = 0; kv_blk < kv_blocks; ++kv_blk) {
        const int kv_blk_start = kv_blk * FA_BLOCK_N;
        const int kv_blk_len = min(FA_BLOCK_N, total_k - kv_blk_start);

        float scores[FA_BLOCK_N];
        for (int j = 0; j < FA_BLOCK_N; ++j) {
            scores[j] = 0.0f;
        }

        // Accumulate partial Q*K^T across head_dim strips
        for (int chunk = 0; chunk < num_hd_chunks; ++chunk) {
            const int hd_base = chunk * FA_BLOCK_HEAD_DIM;
            const int hd_len = min(FA_BLOCK_HEAD_DIM, head_dim - hd_base);

            // Cooperative load of Q[FA_BLOCK_M, hd_len]
            for (int idx = tid; idx < FA_BLOCK_M * hd_len; idx += FA_BLOCK_SIZE) {
                const int qr = idx / hd_len;
                const int qc = idx % hd_len;
                const int abs_qr = q_start + qr;
                float val = 0.0f;
                if (abs_qr < total_q) {
                    const int q_off = (abs_qr * num_heads + head_idx) * head_dim + hd_base + qc;
                    val = __bfloat162float(Q[q_off]);
                }
                lds_Q[qr * FA_BLOCK_HEAD_DIM + qc] = val;
            }

            // Cooperative load of K[kv_blk_len, hd_len]
            for (int idx = tid; idx < kv_blk_len * hd_len; idx += FA_BLOCK_SIZE) {
                const int kr = idx / hd_len;
                const int kc = idx % hd_len;
                const int abs_kr = kv_blk_start + kr;
                const int k_off = (abs_kr * num_heads + head_idx) * head_dim + hd_base + kc;
                lds_K[kr * FA_BLOCK_HEAD_DIM + kc] = __bfloat162float(K[k_off]);
            }

            __syncthreads();

            if (q_abs_row < total_q) {
                for (int d = lane16; d < hd_len; d += FA_THREADS_PER_Q_ROW) {
                    const float qv = lds_Q[q_local_row * FA_BLOCK_HEAD_DIM + d];
                    for (int j = 0; j < kv_blk_len; ++j) {
                        scores[j] += qv * lds_K[j * FA_BLOCK_HEAD_DIM + d];
                    }
                }
            }

            __syncthreads();
        }

        // Reduce partial dot products across the 16 lanes owning the same Q row
        // Safe to call across all active wavefront lanes (16 divides 64)
        for (int j = 0; j < kv_blk_len; ++j) {
            scores[j] = subwarp16_reduce_sum(scores[j], DPP_MASK_FULL) * scale;
        }

        float m_curr = m_prev;
        float exp_m_diff = 1.0f;
        float l_curr = 0.0f;

        if (q_abs_row < total_q && kv_blk_len > 0) {
            for (int j = 0; j < kv_blk_len; ++j) {
                m_curr = fmaxf(m_curr, scores[j]);
            }
            exp_m_diff = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_curr);

            for (int j = 0; j < kv_blk_len; ++j) {
                const float p = expf(scores[j] - m_curr);
                scores[j] = p;
                l_curr += p;
            }

            for (int d = lane16, slot = 0; d < head_dim; d += FA_THREADS_PER_Q_ROW, ++slot) {
                acc[slot] *= exp_m_diff;
            }
        }

        // Load V in chunks and accumulate P * V
        for (int chunk = 0; chunk < num_hd_chunks; ++chunk) {
            const int hd_base = chunk * FA_BLOCK_HEAD_DIM;
            const int hd_len = min(FA_BLOCK_HEAD_DIM, head_dim - hd_base);

            for (int idx = tid; idx < kv_blk_len * hd_len; idx += FA_BLOCK_SIZE) {
                const int vr = idx / hd_len;
                const int vc = idx % hd_len;
                const int abs_vr = kv_blk_start + vr;
                const int v_off = (abs_vr * num_heads + head_idx) * head_dim + hd_base + vc;
                lds_V[vr * FA_BLOCK_HEAD_DIM + vc] = __bfloat162float(V[v_off]);
            }

            __syncthreads();

            if (q_abs_row < total_q && kv_blk_len > 0) {
                for (int d = lane16; d < hd_len; d += FA_THREADS_PER_Q_ROW) {
                    const int full_d = hd_base + d;
                    const int slot = full_d / FA_THREADS_PER_Q_ROW;
                    float sum_pv = 0.0f;
                    for (int j = 0; j < kv_blk_len; ++j) {
                        sum_pv += scores[j] * lds_V[j * FA_BLOCK_HEAD_DIM + d];
                    }
                    acc[slot] += sum_pv;
                }
            }

            __syncthreads();
        }

        if (q_abs_row < total_q && kv_blk_len > 0) {
            m_prev = m_curr;
            l_prev = l_prev * exp_m_diff + l_curr;
        }
    }

    // Store normalized output
    if (q_abs_row < total_q) {
        const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        for (int d = lane16, slot = 0; d < head_dim; d += FA_THREADS_PER_Q_ROW, ++slot) {
            const int out_off = (q_abs_row * num_heads + head_idx) * head_dim + d;
            Out[out_off] = __float2bfloat16(acc[slot] * inv_l);
        }
    }
}

// ============================================================================
// Paged decode attention
// Grid: (num_heads, 1, 1), Block: 256 threads = 4 warps of 64 lanes
// Each block processes one head across all KV pages; warps partition pages and
// merge online softmax stats at the end via LDS.
// ============================================================================

__global__ void flash_attn_paged_decode_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    __hip_bfloat16* __restrict__ out,
    int num_heads, int head_dim, int seq_len,
    float scale, int page_size
) {
    extern __shared__ float lds_buf[];
    const int head_idx = static_cast<int>(blockIdx.x);
    if (head_idx >= num_heads || head_dim <= 0 || head_dim > FA_MAX_HEAD_DIM || page_size <= 0) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid / FA_WARP_SIZE;  // 0..3
    const int lane_id = tid % FA_WARP_SIZE;  // 0..63
    constexpr int NUM_WARPS = FA_BLOCK_SIZE / FA_WARP_SIZE;  // 4

    float* lds_m = lds_buf;                     // [NUM_WARPS]
    float* lds_l = lds_m + NUM_WARPS;           // [NUM_WARPS]
    float* lds_acc = lds_l + NUM_WARPS;         // [NUM_WARPS * head_dim]

    // Cache query vector elements per lane across head_dim
    float q_reg[FA_DECODE_MAX_SLOTS];
    float acc_w[FA_DECODE_MAX_SLOTS];
    for (int d = lane_id, s = 0; d < head_dim; d += FA_WARP_SIZE, ++s) {
        q_reg[s] = __bfloat162float(q[head_idx * head_dim + d]);
        acc_w[s] = 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;

    const int num_pages = (seq_len > 0) ? ((seq_len + page_size - 1) / page_size) : 0;

    for (int p = warp_id; p < num_pages; p += NUM_WARPS) {
        const int phys_page = block_table[p];
        if (phys_page < 0) continue;

        const int page_start = p * page_size;
        const int valid_tokens = min(page_size, seq_len - page_start);

        for (int r = 0; r < valid_tokens; ++r) {
            const int kv_base = ((phys_page * page_size + r) * num_heads + head_idx) * head_dim;

            float dot = 0.0f;
            float v_cache_reg[FA_DECODE_MAX_SLOTS];
            for (int d = lane_id, s = 0; d < head_dim; d += FA_WARP_SIZE, ++s) {
                const float kv = __bfloat162float(kv_cache[kv_base + d]);
                dot += q_reg[s] * kv;
                v_cache_reg[s] = kv;
            }

            const float score = warp_reduce_sum(dot, DPP_MASK_FULL) * scale;
            const float m_new = fmaxf(m_w, score);
            const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
            const float beta = expf(score - m_new);

            for (int d = lane_id, s = 0; d < head_dim; d += FA_WARP_SIZE, ++s) {
                acc_w[s] = acc_w[s] * alpha + beta * v_cache_reg[s];
            }

            l_w = l_w * alpha + beta;
            m_w = m_new;
        }
    }

    // Publish each warp's partial softmax state to LDS
    if (lane_id == 0) {
        lds_m[warp_id] = m_w;
        lds_l[warp_id] = l_w;
    }
    for (int d = lane_id, s = 0; d < head_dim; d += FA_WARP_SIZE, ++s) {
        lds_acc[warp_id * head_dim + d] = acc_w[s];
    }

    __syncthreads();

    // Warp 0 reduces across the 4 warps and writes final output
    if (warp_id == 0) {
        float m_tot = -INFINITY;
        for (int w = 0; w < NUM_WARPS; ++w) {
            m_tot = fmaxf(m_tot, lds_m[w]);
        }

        float l_tot = 0.0f;
        float weights[NUM_WARPS];
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (lds_l[w] > 0.0f && lds_m[w] > -INFINITY) {
                weights[w] = expf(lds_m[w] - m_tot);
                l_tot += lds_l[w] * weights[w];
            } else {
                weights[w] = 0.0f;
            }
        }

        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        for (int d = lane_id; d < head_dim; d += FA_WARP_SIZE) {
            float sum = 0.0f;
            for (int w = 0; w < NUM_WARPS; ++w) {
                sum += lds_acc[w * head_dim + d] * weights[w];
            }
            out[head_idx * head_dim + d] = __float2bfloat16(sum * inv_l);
        }
    }
}

// ============================================================================
// HIP Graph capture for paged decode
// ============================================================================

hipError_t DecodeGraph::capture(
    const __hip_bfloat16* q, const __hip_bfloat16* kv_cache, const int* block_table,
    __hip_bfloat16* out, int num_heads, int head_dim, int seq_len,
    float scale, int page_size, hipStream_t capture_stream
) {
    if (!q || !kv_cache || !block_table || !out ||
        num_heads <= 0 || head_dim <= 0 || head_dim > FA_MAX_HEAD_DIM || page_size <= 0) {
        return hipErrorInvalidValue;
    }

    destroy();
    this->stream = capture_stream;

    hipError_t err = hipStreamBeginCapture(capture_stream, hipStreamCaptureModeGlobal);
    if (err != hipSuccess) return err;

    err = launch_flash_attn_paged_decode(
        q, kv_cache, block_table, out, num_heads, head_dim, seq_len,
        scale, page_size, capture_stream
    );
    if (err != hipSuccess) {
        hipGraph_t aborted = nullptr;
        hipStreamEndCapture(capture_stream, &aborted);
        if (aborted) hipGraphDestroy(aborted);
        return err;
    }

    err = hipStreamEndCapture(capture_stream, &graph);
    if (err != hipSuccess) return err;

    err = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if (err != hipSuccess) {
        hipGraphDestroy(graph);
        graph = nullptr;
        return err;
    }

    captured = true;
    return hipSuccess;
}

hipError_t DecodeGraph::launch() {
    if (!captured || !exec) return hipErrorInvalidValue;
    return hipGraphLaunch(exec, stream);
}

void DecodeGraph::destroy() {
    if (exec) {
        hipGraphExecDestroy(exec);
        exec = nullptr;
    }
    if (graph) {
        hipGraphDestroy(graph);
        graph = nullptr;
    }
    captured = false;
}

// ============================================================================
// Host launchers
// ============================================================================

hipError_t launch_flash_attn_forward(
    const __hip_bfloat16* Q, const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* Out, int total_q, int total_k, int num_heads, int head_dim,
    float scale, hipStream_t stream
) {
    if (!Q || !K || !V || !Out || total_q <= 0 || total_k < 0 ||
        num_heads <= 0 || head_dim <= 0 || head_dim > FA_MAX_HEAD_DIM) {
        return hipErrorInvalidValue;
    }

    dim3 block(FA_BLOCK_SIZE);
    dim3 grid(
        static_cast<unsigned int>((total_q + FA_BLOCK_M - 1) / FA_BLOCK_M),
        static_cast<unsigned int>(num_heads),
        1
    );

    // LDS: Q_tile + K_tile + V_tile
    size_t lds_bytes = (FA_BLOCK_M * FA_BLOCK_HEAD_DIM +
                        FA_BLOCK_N * FA_BLOCK_HEAD_DIM +
                        FA_BLOCK_N * FA_BLOCK_HEAD_DIM) * sizeof(float);

    hipLaunchKernelGGL(
        flash_attn_forward_kernel,
        grid, block, lds_bytes, stream,
        Q, K, V, Out, total_q, total_k, num_heads, head_dim, scale
    );
    return hipGetLastError();
}

hipError_t launch_flash_attn_paged_decode(
    const __hip_bfloat16* q, const __hip_bfloat16* kv_cache, const int* block_table,
    __hip_bfloat16* out, int num_heads, int head_dim, int seq_len,
    float scale, int page_size, hipStream_t stream
) {
    if (!q || !kv_cache || !block_table || !out ||
        num_heads <= 0 || head_dim <= 0 || head_dim > FA_MAX_HEAD_DIM ||
        seq_len < 0 || page_size <= 0) {
        return hipErrorInvalidValue;
    }

    constexpr int NUM_WARPS = FA_BLOCK_SIZE / FA_WARP_SIZE;
    dim3 block(FA_BLOCK_SIZE);
    dim3 grid(static_cast<unsigned int>(num_heads));

    size_t lds_bytes = (2 * NUM_WARPS + NUM_WARPS * head_dim) * sizeof(float);

    hipLaunchKernelGGL(
        flash_attn_paged_decode_kernel,
        grid, block, lds_bytes, stream,
        q, kv_cache, block_table, out,
        num_heads, head_dim, seq_len, scale, page_size
    );
    return hipGetLastError();
}

} // namespace nexus::cdna3
