#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hip/hip_graph.h>

namespace nexus::cdna3 {

// ============================================================================
// CDNA3 Flash Attention parameters
// Target: gfx942, BF16/FP16
// HBM3: 5.3 TB/s, Infinity Cache: 17.2 TB/s
// 4 XCDs on MI300X
// ============================================================================

// Flash Attention block sizes
constexpr int FA_BLOCK_M = 128;   // Q block size (rows)
constexpr int FA_BLOCK_N = 64;    // KV block size (cols)
constexpr int FA_HEAD_DIM = 128;  // head dimension
constexpr int FA_BLOCK_HEAD_DIM = 32;  // head dim sub-chunk for LDS

// Thread block config
constexpr int FA_BLOCK_SIZE = 256;   // 4 wavefronts
constexpr int FA_WARP_SIZE = 64;

// Paged KV cache
constexpr int KV_PAGE_SIZE = 16;   // tokens per page
constexpr int KV_BLOCK_TABLE_ENTRIES = 1024;

// DPP (Data Parallel Primitive) mask for lane exchanges
// Used for warp-level reductions in softmax
constexpr uint32_t DPP_MASK_FULL = 0xFFFFFFFF;
constexpr uint32_t DPP_MASK_HALF = 0x0000003F;  // first warp

// XCD partitioning: 4 XCDs, KV cache partitioned by head groups
constexpr int NUM_XCD = 4;

// ============================================================================
// Kernel declarations
// ============================================================================

// Flash Attention forward (prefill) - tiled softmax with online softmax
__global__ void flash_attn_forward_kernel(
    const hip_bf16* __restrict__ Q,   // [total_q, num_heads, head_dim]
    const hip_bf16* __restrict__ K,   // [total_k, num_heads, head_dim]
    const hip_bf16* __restrict__ V,   // [total_k, num_heads, head_dim]
    hip_bf16* __restrict__ Out,       // [total_q, num_heads, head_dim]
    int total_q, int total_k, int num_heads, int head_dim,
    float scale
);

// Paged decode attention (single token decode)
// KV cache stored in paged format, block table maps logical->physical pages
__global__ void flash_attn_paged_decode_kernel(
    const hip_bf16* __restrict__ q,           // [num_heads, head_dim] - single query
    const hip_bf16* __restrict__ kv_cache,    // [num_pages, page_size, num_heads, head_dim]
    const int* __restrict__ block_table,      // [max_seq, ] physical page per logical position
    hip_bf16* __restrict__ out,               // [num_heads, head_dim]
    int num_heads, int head_dim, int seq_len,
    float scale, int page_size
);

// HIP Graph capture wrapper for paged decode
struct DecodeGraph {
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    hipStream_t stream = nullptr;
    bool captured = false;

    hipError_t capture(
        const hip_bf16* q, const hip_bf16* kv_cache, const int* block_table,
        hip_bf16* out, int num_heads, int head_dim, int seq_len,
        float scale, int page_size, hipStream_t stream
    );

    hipError_t launch();

    void destroy();
};

// ============================================================================
// Config
// ============================================================================

struct FlashAttnConfig {
    int num_heads;
    int head_dim;
    int page_size;
    int num_xcd;           // 4 for MI300X
    bool use_dpp;          // use DPP lane exchanges
    bool use_graph;        // use HIP Graphs for decode
    bool use_infinity_cache;  // hint to use Infinity Cache for KV
};

// Tile structure sketch (documented):
//
// Forward (prefill):
//   - Block(256 threads) computes a 128x64 output tile (Q_block x KV_block)
//   - Q tile: 128 rows x head_dim, loaded in chunks of 32 head_dim
//   - K/V tiles: 64 rows x head_dim, loaded in chunks of 32 head_dim
//   - LDS: Q_tile (128x32) + K_tile (64x32) + V_tile (64x32) = ~12KB per stage
//   - Online softmax: track m (max) and l (sum) across KV blocks
//   - Each thread computes 8x8 output elements
//
// Paged decode:
//   - Block(256 threads) handles all heads for one query token
//   - KV cache accessed via block table (paged)
//   - DPP lane exchange (ds_permute/ds_swizzle) for warp-level sum reduction
//   - Each warp handles a subset of heads
//   - 4 XCD partitioning: head groups assigned to XCDs via hipStreamPerDevice
//
// HIP Graphs:
//   - Decode kernel launch captured once, replayed each step
//   - Cuts launch overhead ~2x for short decode steps

} // namespace nexus::cdna3
