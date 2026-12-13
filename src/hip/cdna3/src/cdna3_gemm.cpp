/*
 * Red Panda License v1.0 (December 2026)
 * Copyright (c) 2026 Mayank (GitHub: mayankreseracher)
 * All rights reserved.
 *
 * Source-available license. See LICENSE at the repository root for full
 * terms, including restrictions on use in Restricted Regions.
 */

#include "cdna3_gemm.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace nexus::cdna3 {

// ============================================================================
// CDNA3 MFMA helper (16x16x16 BF16 -> F32)
// Lane mapping on CDNA3 wave64 for v_mfma_f32_16x16x16bf16_1k:
//   - col_in_tile = lane_id % 16
//   - row_group   = lane_id / 16 (0..3)
//   - A input: 4 bf16 at row = col_in_tile, k = 4*row_group + 0..3
//   - B input: 4 bf16 at col = col_in_tile, k = 4*row_group + 0..3
//   - D output: 4 f32 at col = col_in_tile, rows = 4*row_group + 0..3
// ============================================================================

#if defined(__AMDGCN__) && (defined(__gfx942__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx90a__))
using mfma_i16x4 = short __attribute__((ext_vector_type(4)));
using mfma_f32x4 = float __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ short bf16_to_raw_short(__hip_bfloat16 v) {
    __hip_bfloat16_raw raw = v;
    short s;
    std::memcpy(&s, &raw, sizeof(s));
    return s;
}
#endif

// ============================================================================
// Main GEMM kernel: C[M, N] = alpha * A[M, K] * B[N, K]^T + beta * C[M, N]
// Block(256 threads = 4 warps) computes 128x128 output tile
// Each warp computes a 64x64 quadrant (4x4 grid of 16x16 tiles)
// ============================================================================

__global__ void mfma_gemm_bf16_kernel(
    const __hip_bfloat16* __restrict__ A,
    const __hip_bfloat16* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    float alpha, float beta
) {
    extern __shared__ __hip_bfloat16 lds_buf[];
    __hip_bfloat16* lds_A = lds_buf;                     // [BLOCK_ROWS][BLOCK_K] = 128x16
    __hip_bfloat16* lds_B = lds_buf + LDS_TILE_A_ELEMS;  // [BLOCK_COLS][BLOCK_K] = 128x16

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid / WARP_SIZE;     // 0..3
    const int lane_id = tid % WARP_SIZE;     // 0..63

    const int m_base = static_cast<int>(blockIdx.y) * BLOCK_ROWS;
    const int n_base = static_cast<int>(blockIdx.x) * BLOCK_COLS;

    // Warp's 64x64 quadrant within the 128x128 block
    const int warp_quad_m = warp_id / 2;   // 0 or 1
    const int warp_quad_n = warp_id % 2;   // 0 or 1

    const int warp_m_local = warp_quad_m * (WARP_ROW_TILES * MMA_M);  // 0 or 64
    const int warp_n_local = warp_quad_n * (WARP_COL_TILES * MMA_N);  // 0 or 64

    const int col_in_tile = lane_id % 16;          // 0..15
    const int row_in_tile_base = 4 * (lane_id / 16);  // 0, 4, 8, 12

    // Accumulators: 4x4 MFMA tiles per warp, 4 F32 elements per lane per tile
    float acc[WARP_ROW_TILES][WARP_COL_TILES][4];
    #pragma unroll
    for (int wm = 0; wm < WARP_ROW_TILES; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < WARP_COL_TILES; ++wn) {
            acc[wm][wn][0] = 0.0f;
            acc[wm][wn][1] = 0.0f;
            acc[wm][wn][2] = 0.0f;
            acc[wm][wn][3] = 0.0f;
        }
    }

    const int k_tiles = (K + BLOCK_K - 1) / BLOCK_K;

    for (int k_step = 0; k_step < k_tiles; ++k_step) {
        const int k_base = k_step * BLOCK_K;

        // Cooperative load of A tile [128, 16] and B tile [128, 16] into LDS
        // 256 threads * 8 elems = 2048 elems
        constexpr int ELEMS_PER_THREAD = LDS_TILE_A_ELEMS / BLOCK_SIZE;  // 8
        const int tid_base = tid * ELEMS_PER_THREAD;

        for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
            const int elem_idx = tid_base + i;
            const int r = elem_idx / BLOCK_K;
            const int c = elem_idx % BLOCK_K;
            const int gr = m_base + r;
            const int gc = k_base + c;
            lds_A[r * BLOCK_K + c] = (gr < M && gc < K) ? A[gr * K + gc] : __float2bfloat16(0.0f);
        }

        for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
            const int elem_idx = tid_base + i;
            const int r = elem_idx / BLOCK_K;
            const int c = elem_idx % BLOCK_K;
            const int gr = n_base + r;
            const int gc = k_base + c;
            lds_B[r * BLOCK_K + c] = (gr < N && gc < K) ? B[gr * K + gc] : __float2bfloat16(0.0f);
        }

        __syncthreads();

#if defined(__AMDGCN__) && (defined(__gfx942__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx90a__))
        const int k_grp = 4 * (lane_id / 16);
        mfma_i16x4 a_frags[WARP_ROW_TILES];
        mfma_i16x4 b_frags[WARP_COL_TILES];

        #pragma unroll
        for (int wm = 0; wm < WARP_ROW_TILES; ++wm) {
            const int a_row = warp_m_local + wm * MMA_M + col_in_tile;
            a_frags[wm] = mfma_i16x4{
                bf16_to_raw_short(lds_A[a_row * BLOCK_K + k_grp + 0]),
                bf16_to_raw_short(lds_A[a_row * BLOCK_K + k_grp + 1]),
                bf16_to_raw_short(lds_A[a_row * BLOCK_K + k_grp + 2]),
                bf16_to_raw_short(lds_A[a_row * BLOCK_K + k_grp + 3])
            };
        }

        #pragma unroll
        for (int wn = 0; wn < WARP_COL_TILES; ++wn) {
            const int b_col = warp_n_local + wn * MMA_N + col_in_tile;
            b_frags[wn] = mfma_i16x4{
                bf16_to_raw_short(lds_B[b_col * BLOCK_K + k_grp + 0]),
                bf16_to_raw_short(lds_B[b_col * BLOCK_K + k_grp + 1]),
                bf16_to_raw_short(lds_B[b_col * BLOCK_K + k_grp + 2]),
                bf16_to_raw_short(lds_B[b_col * BLOCK_K + k_grp + 3])
            };
        }

        #pragma unroll
        for (int wm = 0; wm < WARP_ROW_TILES; ++wm) {
            #pragma unroll
            for (int wn = 0; wn < WARP_COL_TILES; ++wn) {
                mfma_f32x4 c_in{acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3]};
                mfma_f32x4 d_out = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                    a_frags[wm], b_frags[wn], c_in, 0, 0, 0
                );
                acc[wm][wn][0] = d_out[0];
                acc[wm][wn][1] = d_out[1];
                acc[wm][wn][2] = d_out[2];
                acc[wm][wn][3] = d_out[3];
            }
        }
#else
        // Host / portable fallback preserving identical lane-to-tile mapping
        for (int wm = 0; wm < WARP_ROW_TILES; ++wm) {
            for (int wn = 0; wn < WARP_COL_TILES; ++wn) {
                const int b_col = warp_n_local + wn * MMA_N + col_in_tile;
                for (int r = 0; r < 4; ++r) {
                    const int a_row = warp_m_local + wm * MMA_M + row_in_tile_base + r;
                    float sum = 0.0f;
                    for (int kk = 0; kk < BLOCK_K; ++kk) {
                        sum += __bfloat162float(lds_A[a_row * BLOCK_K + kk]) *
                               __bfloat162float(lds_B[b_col * BLOCK_K + kk]);
                    }
                    acc[wm][wn][r] += sum;
                }
            }
        }
#endif

        __syncthreads();
    }

    // Store accumulators to global memory C[M, N]
    for (int wm = 0; wm < WARP_ROW_TILES; ++wm) {
        for (int wn = 0; wn < WARP_COL_TILES; ++wn) {
            const int gc = n_base + warp_n_local + wn * MMA_N + col_in_tile;
            if (gc < N) {
                for (int r = 0; r < 4; ++r) {
                    const int gr = m_base + warp_m_local + wm * MMA_M + row_in_tile_base + r;
                    if (gr < M) {
                        const float c_prev = (beta != 0.0f) ? (beta * C[gr * N + gc]) : 0.0f;
                        C[gr * N + gc] = alpha * acc[wm][wn][r] + c_prev;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Host launcher
// ============================================================================

hipError_t launch_mfma_gemm_bf16(
    const __hip_bfloat16* A, const __hip_bfloat16* B, float* C,
    int M, int N, int K, float alpha, float beta, hipStream_t stream
) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        return hipErrorInvalidValue;
    }

    dim3 block(BLOCK_SIZE);
    dim3 grid(
        static_cast<unsigned int>((N + BLOCK_COLS - 1) / BLOCK_COLS),
        static_cast<unsigned int>((M + BLOCK_ROWS - 1) / BLOCK_ROWS)
    );

    size_t lds_bytes = LDS_BUFFER_SIZE * sizeof(__hip_bfloat16);

    hipLaunchKernelGGL(
        mfma_gemm_bf16_kernel,
        grid, block, lds_bytes, stream,
        A, B, C, M, N, K, alpha, beta
    );
    return hipGetLastError();
}

} // namespace nexus::cdna3
