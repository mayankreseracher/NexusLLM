#pragma once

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

// Each thread computes a 4x4 sub-tile within its MFMA tile
// 64 threads / 16 threads per 16x16 tile = 4 tiles per warp in flight
// Each thread handles 4x4 = 16 F32 elements per MFMA
constexpr int THREAD_TILE_M = 4;
constexpr int THREAD_TILE_N = 4;

// LDS layout (double buffered)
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

// Cache line: 128B = 64 BF16 elements
// Coalesced load: 128 threads * 4 bytes = 512B per wave = 4 cache lines

struct GemmConfig {
    int M, N, K;
    int grid_x, grid_y;
    int block_size;
    size_t lds_bytes;
};

// Kernel declaration
__global__ void mfma_gemm_bf16_kernel(
    const hip_bf16* __restrict__ A,
    const hip_bf16* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    float alpha, float beta
);

// Host launcher
hipError_t launch_mfma_gemm_bf16(
    const hip_bf16* A, const hip_bf16* B, float* C,
    int M, int N, int K, float alpha, float beta,
    hipStream_t stream = 0
);

// Tile structure sketch:
//
// Block(256 threads = 4 wavefronts) computes 128x128 output tile:
//   - 4 warps, each warp computes 64x64 quadrant (rows 0-63 or 64-127, cols 0-63 or 64-127)
//   - Each warp: 4x4 array of 16x16 MFMA tiles = 16 MFMA ops per K-step
//   - Each thread: computes 4x4 F32 sub-elements across assigned MFMA tiles
//
// LDS (16KB per block, double buffered):
//   Buffer ping/pong:
//     Tile A: 128 rows x 16 cols BF16 = 4KB
//     Tile B: 128 rows x 16 cols BF16 = 4KB
//   Total per buffer: 8KB, double buffered: 16KB (fits in 32KB L1)
//
// Pipeline (4 stages):
//   Stage N+3: async global->LDS copy for tile K+3
//   Stage N+2: async global->LDS copy for tile K+2
//   Stage N+1: MFMA compute on tile K+1 (from LDS)
//   Stage N:   MFMA compute on tile K   (from LDS)
//   Overlap: HBM3 read of next tiles while current tiles compute
//
// K-split: reduction dimension chunked in BLOCK_K=16 steps,
// each step loads 128x16 A-tile and 128x16 B-tile from HBM3

} // namespace nexus::cdna3
