#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace nexus::cdna3 {

// ============================================================================
// CDNA3 (MI300X) MFMA GEMM tile parameters
// Target: gfx942, BF16, v_mfma_f32_16x16x16bf16
// Peak BF16: 1,307 TFLOPS, target >= 80% = 1,045 TFLOPS
// HBM3: 5.3 TB/s, Infinity Cache: 17.2 TB/s
// ============================================================================

// MFMA instruction dimensions
constexpr int MMA_M = 16;   // output rows per MFMA
constexpr int MMA_N = 16;   // output cols per MFMA
constexpr int MMA_K = 16;   // reduction depth per MFMA

// Block tile dimensions (output per thread block)
constexpr int BLOCK_ROW_TILES = 8;   // 8 * 16 = 128 rows
constexpr int BLOCK_COL_TILES = 8;   // 8 * 16 = 128 cols
constexpr int BLOCK_ROWS = BLOCK_ROW_TILES * MMA_M;   // 128
constexpr int BLOCK_COLS = BLOCK_COL_TILES * MMA_N;   // 128
constexpr int BLOCK_K = MMA_K;                          // 16 reduction step

// Thread block configuration
constexpr int BLOCK_SIZE = 256;       // 4 wavefronts of 64
constexpr int WARP_SIZE = 64;
constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;  // 4

// Warp tile: each warp computes 64x64 = 4x4 MFMA tiles
constexpr int WARP_ROW_TILES = 4;    // 4 * 16 = 64 rows per warp
constexpr int WARP_COL_TILES = 4;    // 4 * 16 = 64 cols per warp

// Each lane within a 64-lane wavefront computes 4 F32 elements per 16x16 MFMA
// tile (total 4x4x4 = 64 F32 elements per lane across the warp's 64x64 tile).
constexpr int THREAD_TILE_M = 4;
constexpr int THREAD_TILE_N = 1;

// LDS layout
// Tile A: BLOCK_ROWS x BLOCK_K = 128 x 16 BF16 = 4096 bytes per buffer
// Tile B: BLOCK_COLS x BLOCK_K = 128 x 16 BF16 = 4096 bytes per buffer
// Double buffer: 2 * 8KB = 16KB LDS
constexpr int LDS_TILE_A_ELEMS = BLOCK_ROWS * BLOCK_K;   // 2048
constexpr int LDS_TILE_B_ELEMS = BLOCK_COLS * BLOCK_K;   // 2048
constexpr int LDS_BUFFER_SIZE = LDS_TILE_A_ELEMS + LDS_TILE_B_ELEMS;  // 4096 elems
constexpr int LDS_DOUBLE_BUFFER = 2;
constexpr int LDS_TOTAL_ELEMS = LDS_BUFFER_SIZE * LDS_DOUBLE_BUFFER;  // 8192 elems = 16KB

// Pipeline stages: async copy depth
constexpr int PIPELINE_STAGES = 4;

struct GemmConfig {
    int M, N, K;
    int grid_x, grid_y;
    int block_size;
    size_t lds_bytes;
};

// Kernel declaration: C = alpha * A * B^T + beta * C
// A: [M, K] row-major, B: [N, K] row-major (transposed K x N), C: [M, N] row-major
__global__ void mfma_gemm_bf16_kernel(
    const __hip_bfloat16* __restrict__ A,
    const __hip_bfloat16* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    float alpha, float beta
);

// Host launcher
hipError_t launch_mfma_gemm_bf16(
    const __hip_bfloat16* A, const __hip_bfloat16* B, float* C,
    int M, int N, int K, float alpha, float beta,
    hipStream_t stream = 0
);

} // namespace nexus::cdna3
