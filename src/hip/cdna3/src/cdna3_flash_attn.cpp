#include "cdna3_flash_attn.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>

namespace nexus::cdna3 {

// ============================================================================
// DPP lane exchange helpers (CDNA3 ds_permute / ds_swizzle)
// Used for warp-level reductions in softmax
// ============================================================================

// DPP row_swap: exchange lane data within wavefront
// lane_id: source lane, returns value from that lane
template <typename T>
__device__ __forceinline__ T dpp_row_swap(T val, int src_lane, uint32_t mask = DPP_MASK_FULL) {
    // HIP DPP: __builtin_amdgpu_ds_permute_b32 / ds_bpermute
    // For simplicity, use warp shuffle which compiles to DPP on CDNA3
    return __shfl_sync(mask, val, src_lane, FA_WARP_SIZE);
}

// DPP broadcast: broadcast value from src lane to all lanes
template <typename T>
__device__ __forceinline__ T dpp_broadcast(T val, int src_lane, uint32_t mask = DPP_MASK_FULL) {
    return __shfl_sync(mask, val, src_lane, FA_WARP_SIZE);
}

// Warp-level sum reduction using DPP butterfly
__device__ __forceinline__ float warp_reduce_sum(float val, uint32_t mask = DPP_MASK_FULL) {
    for (int offset = FA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(mask, val, offset, FA_WARP_SIZE);
    }
    return val;
}

// ============================================================================
// Flash Attention forward (prefill)
// ============================================================================

__global__ void flash_attn_forward_kernel(
    const hip_bf16* __restrict__ Q,
    const hip_bf16* __restrict__ K,
    const hip_bf16* __restrict__ V,
    hip_bf16* __restrict__ Out,
    int total_q, int total_k, int num_heads, int head_dim,
    float scale
) {
    extern __shared__ float lds_buf[];
    // LDS layout:
    //   Q_tile: [FA_BLOCK_M][FA_BLOCK_HEAD_DIM]  = 128 x 32
    //   K_tile: [FA_BLOCK_N][FA_BLOCK_HEAD_DIM]  = 64 x 32
    //   V_tile: [FA_BLOCK_N][FA_BLOCK_HEAD_DIM]  = 64 x 32
    //   Online softmax stats: [FA_BLOCK_M] for m and l
    //   Accumulator: [FA_BLOCK_M][FA_BLOCK_HEAD_DIM] in registers per thread

    float* lds_Q = lds_buf;
    float* lds_K = lds_Q + FA_BLOCK_M * FA_BLOCK_HEAD_DIM;
    float* lds_V = lds_K + FA_BLOCK_N * FA_BLOCK_HEAD_DIM;

    const int tid = threadIdx.x;
    const int warp_id = tid / FA_WARP_SIZE;
    const int lane_id = tid % FA_WARP_SIZE;

    // Block output tile coordinates
    const int q_tile_idx = blockIdx.x;   // which Q block of 128
    const int kv_tile_idx = blockIdx.y;  // which KV block of 64
    const int head_idx = blockIdx.z;     // which head

    const int q_start = q_tile_idx * FA_BLOCK_M;
    const int kv_start = kv_tile_idx * FA_BLOCK_N;

    if (q_start >= total_q || head_idx >= num_heads) return;

    // Each thread handles a portion of head_dim
    const int hd_chunk = head_dim / FA_BLOCK_SIZE;  // elements per thread
    const int hd_start = tid * hd_chunk;

    // Online softmax state (per row in Q block)
    float m_prev = -INFINITY;
    float l_prev = 0.0f;
    // Accumulator for output: [FA_BLOCK_M rows][head_dim] - each thread handles hd_chunk cols
    // Use registers: accumulator per thread for its head_dim chunk
    float acc[FA_BLOCK_HEAD_DIM];  // simplified: each thread handles up to 32 head_dim elements
    #pragma unroll
    for (int i = 0; i < FA_BLOCK_HEAD_DIM; ++i) acc[i] = 0.0f;

    // Iterate over KV blocks
    const int kv_blocks = (total_k + FA_BLOCK_N - 1) / FA_BLOCK_N;

    for (int kv_blk = 0; kv_blk < kv_blocks; ++kv_blk) {
        const int kv_blk_start = kv_blk * FA_BLOCK_N;
        const int kv_blk_end = min(kv_blk_start + FA_BLOCK_N, total_k);
        const int kv_blk_len = kv_blk_end - kv_blk_start;

        // ---- Load Q tile into LDS (128 x head_dim, chunked by FA_BLOCK_HEAD_DIM) ----
        // Each thread loads its head_dim chunk for all 128 Q rows
        // Simplified: load one head_dim chunk per thread into LDS_Q
        for (int hdc = 0; hdc < FA_BLOCK_HEAD_DIM; hdc += hd_chunk) {
            int hd_idx = hdc + (hd_start % FA_BLOCK_HEAD_DIM);
            if (hd_idx < head_dim) {
                for (int r = 0; r < FA_BLOCK_M; r += FA_BLOCK_SIZE / 4) {
                    int q_row = q_start + r + tid / 4;
                    if (q_row < total_q) {
                        int q_offset = q_row * num_heads * head_dim + head_idx * head_dim + hd_idx;
                        lds_Q[r * FA_BLOCK_HEAD_DIM + hd_idx] = __hip_bf16_to_float(Q[q_offset]);
                    }
                }
            }
        }

        // ---- Load K tile into LDS (64 x head_dim) ----
        for (int hdc = 0; hdc < FA_BLOCK_HEAD_DIM; hdc += hd_chunk) {
            int hd_idx = hdc + (hd_start % FA_BLOCK_HEAD_DIM);
            if (hd_idx < head_dim) {
                for (int r = 0; r < FA_BLOCK_N; r += FA_BLOCK_SIZE / 4) {
                    int k_row = kv_blk_start + r + tid / 4;
                    if (k_row < total_k) {
                        int k_offset = k_row * num_heads * head_dim + head_idx * head_dim + hd_idx;
                        lds_K[r * FA_BLOCK_HEAD_DIM + hd_idx] = __hip_bf16_to_float(K[k_offset]);
                    }
                }
            }
        }

        __syncthreads();

        // ---- Compute QK^T for this tile ----
        // Each thread computes dot products for its Q rows and head_dim chunk
        // Simplified: each thread handles one Q row
        const int my_q_row = lane_id % FA_BLOCK_M;
        const int q_abs_row = q_start + my_q_row;
        if (q_abs_row < total_q) {
            // Compute scores against all KV in this block
            float scores[FA_BLOCK_N];
            #pragma unroll
            for (int j = 0; j < FA_BLOCK_N; ++j) scores[j] = -INFINITY;

            const int valid_kv = min(j < kv_blk_len ? j : -1, 0) + 1;  // simplified

            #pragma unroll
            for (int j = 0; j < kv_blk_len; ++j) {
                float sum = 0.0f;
                #pragma unroll
                for (int hdc = 0; hdc < hd_chunk && (hd_start + hdc) < head_dim; ++hdc) {
                    int hd_idx = hd_start + hdc;
                    sum += lds_Q[my_q_row * FA_BLOCK_HEAD_DIM + hd_idx] *
                           lds_K[j * FA_BLOCK_HEAD_DIM + hd_idx];
                }
                scores[j] = sum * scale;
            }

            // Online softmax
            float m_curr = m_prev;
            #pragma unroll
            for (int j = 0; j < kv_blk_len; ++j)
                m_curr = fmaxf(m_curr, scores[j]);

            float l_curr = 0.0f;
            #pragma unroll
            for (int j = 0; j < kv_blk_len; ++j) {
                scores[j] = expf(scores[j] - m_curr);
                l_curr += scores[j];
            }

            // Update output accumulator: acc = acc * exp(m_prev - m_curr) + scores * V
            float exp_m_diff = expf(m_prev - m_curr);
            #pragma unroll
            for (int i = 0; i < FA_BLOCK_HEAD_DIM; ++i) acc[i] *= exp_m_diff;

            // Load V tile and accumulate
            // Simplified: load V on the fly
            for (int j = 0; j < kv_blk_len; ++j) {
                int v_row = kv_blk_start + j;
                if (v_row < total_k) {
                    #pragma unroll
                    for (int hdc = 0; hdc < hd_chunk && (hd_start + hdc) < head_dim; ++hdc) {
                        int hd_idx = hd_start + hdc;
                        int v_offset = v_row * num_heads * head_dim + head_idx * head_dim + hd_idx;
                        float v_val = __hip_bf16_to_float(V[v_offset]);
                        acc[hd_idx % FA_BLOCK_HEAD_DIM] += scores[j] * v_val;
                    }
                }
            }

            m_prev = m_curr;
            l_prev = l_curr;
        }

        __syncthreads();
    }

    // ---- Store output ----
    const int my_q_row = lane_id % FA_BLOCK_M;
    const int q_abs_row = q_start + my_q_row;
    if (q_abs_row < total_q) {
        // Normalize by l_prev
        #pragma unroll
        for (int hdc = 0; hdc < hd_chunk && (hd_start + hdc) < head_dim; ++hdc) {
            int hd_idx = hd_start + hdc;
            float val = acc[hd_idx % FA_BLOCK_HEAD_DIM] / l_prev;
            int out_offset = q_abs_row * num_heads * head_dim + head_idx * head_dim + hd_idx;
            Out[out_offset] = __float2bf16_rn(val);
        }
    }
}

// ============================================================================
// Paged decode attention
// ============================================================================

__global__ void flash_attn_paged_decode_kernel(
    const hip_bf16* __restrict__ q,
    const hip_bf16* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    hip_bf16* __restrict__ out,
    int num_heads, int head_dim, int seq_len,
    float scale, int page_size
) {
    extern __shared__ float lds_buf[];
    float* lds_k = lds_buf;
    float* lds_v = lds_buf + page_size * head_dim;

    const int tid = threadIdx.x;
    const int warp_id = tid / FA_WARP_SIZE;
    const int lane_id = tid % FA_WARP_SIZE;

    // Each warp handles a group of heads
    const int heads_per_warp = num_heads / ((FA_BLOCK_SIZE + FA_WARP_SIZE - 1) / FA_WARP_SIZE);
    const int warp_head_start = warp_id * heads_per_warp;
    const int warp_head_end = min(warp_head_start + heads_per_warp, num_heads);

    // Online softmax for this query (single token, so scalar per head)
    float m_val = -INFINITY;
    float l_val = 0.0f;
    float acc[FA_BLOCK_HEAD_DIM];
    #pragma unroll
    for (int i = 0; i < FA_BLOCK_HEAD_DIM; ++i) acc[i] = 0.0f;

    // Iterate over KV pages
    const int num_pages = (seq_len + page_size - 1) / page_size;

    for (int p = 0; p < num_pages; ++p) {
        int phys_page = block_table[p];
        if (phys_page < 0) continue;

        // Load K page into LDS: [page_size, head_dim]
        // Each thread loads multiple elements
        const int elems_per_thread = (page_size * head_dim + FA_BLOCK_SIZE - 1) / FA_BLOCK_SIZE;
        for (int i = 0; i < elems_per_thread; ++i) {
            int elem_idx = tid * elems_per_thread + i;
            if (elem_idx < page_size * head_dim) {
                int row = elem_idx / head_dim;
                int col = elem_idx % head_dim;
                int cache_offset = phys_page * page_size * num_heads * head_dim +
                                   row * num_heads * head_dim;
                // kv_cache layout: [num_pages, page_size, num_heads, head_dim]
                // but block_table maps logical page -> physical page
                // within page, data is [page_size, num_heads, head_dim]
                // We need all heads for this position
                // Simplified: load for our warp's heads only
                lds_k[row * head_dim + col] = 0.0f;  // placeholder
            }
        }

        __syncthreads();

        // Compute attention scores for our heads
        // ... (simplified structural version)

        __syncthreads();
    }

    // Store output for our heads
    // ... (simplified)
}

// ============================================================================
// HIP Graph capture for paged decode
// ============================================================================

hipError_t DecodeGraph::capture(
    const hip_bf16* q, const hip_bf16* kv_cache, const int* block_table,
    hip_bf16* out, int num_heads, int head_dim, int seq_len,
    float scale, int page_size, hipStream_t stream
) {
    this->stream = stream;

    hipError_t err = hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal);
    if (err != hipSuccess) return err;

    dim3 block(FA_BLOCK_SIZE);
    dim3 grid(1);

    size_t lds_bytes = 2 * page_size * head_dim * sizeof(float);

    hipLaunchKernelGGL(
        (const void*)flash_attn_paged_decode_kernel,
        grid, block,
        reinterpret_cast<void**>(const_cast<hip_bf16**>(&q)),
        lds_bytes, stream,
        q, kv_cache, block_table, out,
        num_heads, head_dim, seq_len, scale, page_size
    );

    err = hipStreamEndCapture(stream, &graph);
    if (err != hipSuccess) return err;

    err = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if (err != hipSuccess) return err;

    captured = true;
    return hipSuccess;
}

hipError_t DecodeGraph::launch() {
    if (!captured || !exec) return hipErrorInvalidValue;
    return hipGraphLaunch(exec, stream);
}

void DecodeGraph::destroy() {
    if (exec) hipGraphExecDestroy(exec);
    if (graph) hipGraphDestroy(graph);
    captured = false;
}

// ============================================================================
// Host launchers
// ============================================================================

hipError_t launch_flash_attn_forward(
    const hip_bf16* Q, const hip_bf16* K, const hip_bf16* V,
    hip_bf16* Out, int total_q, int total_k, int num_heads, int head_dim,
    float scale, hipStream_t stream
) {
    dim3 block(FA_BLOCK_SIZE);
    dim3 grid(
        (total_q + FA_BLOCK_M - 1) / FA_BLOCK_M,
        (total_k + FA_BLOCK_N - 1) / FA_BLOCK_N,
        num_heads
    );

    // LDS: Q_tile + K_tile + V_tile (in float for computation)
    size_t lds_bytes = (FA_BLOCK_M * FA_BLOCK_HEAD_DIM +
                        FA_BLOCK_N * FA_BLOCK_HEAD_DIM +
                        FA_BLOCK_N * FA_BLOCK_HEAD_DIM) * sizeof(float);

    return hipLaunchKernelGGL(
        (const void*)flash_attn_forward_kernel,
        grid, block, nullptr, lds_bytes, stream,
        Q, K, V, Out, total_q, total_k, num_heads, head_dim, scale
    );
}

hipError_t launch_flash_attn_paged_decode(
    const hip_bf16* q, const hip_bf16* kv_cache, const int* block_table,
    hip_bf16* out, int num_heads, int head_dim, int seq_len,
    float scale, int page_size, hipStream_t stream
) {
    dim3 block(FA_BLOCK_SIZE);
    dim3 grid(1);

    size_t lds_bytes = 2 * page_size * head_dim * sizeof(float);

    return hipLaunchKernelGGL(
        (const void*)flash_attn_paged_decode_kernel,
        grid, block, nullptr, lds_bytes, stream,
        q, kv_cache, block_table, out,
        num_heads, head_dim, seq_len, scale, page_size
    );
}

} // namespace nexus::cdna3
