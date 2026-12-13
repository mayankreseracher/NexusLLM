/*
 * Red Panda License v1.0 (December 2026)
 * Copyright (c) 2026 Mayank (GitHub: mayankreseracher)
 * All rights reserved.
 *
 * Source-available license. See LICENSE at the repository root for full
 * terms, including restrictions on use in Restricted Regions.
 */

#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace nexus::cdna3 {

// ============================================================================
// CDNA3 Flash Attention parameters
// Target: gfx942, BF16/FP16
// HBM3: 5.3 TB/s, Infinity Cache: 17.2 TB/s
// 4 XCDs on MI300X
// ============================================================================

// Flash Attention block sizes
constexpr int FA_BLOCK_M = 16;         // Q rows per CTA (16 threads/row -> 256 threads)
constexpr int FA_BLOCK_N = 64;         // KV block size (cols)
constexpr int FA_HEAD_DIM = 128;       // default head dimension
constexpr int FA_BLOCK_HEAD_DIM = 32;  // head dim sub-chunk for LDS

// Thread block config
constexpr int FA_BLOCK_SIZE = 256;     // 4 wavefronts
constexpr int FA_WARP_SIZE = 64;

// Paged KV cache
constexpr int KV_PAGE_SIZE = 16;       // tokens per page
constexpr int KV_BLOCK_TABLE_ENTRIES = 1024;

// DPP (Data Parallel Primitive) 64-bit active lane masks for wave64
constexpr uint64_t DPP_MASK_FULL = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint64_t DPP_MASK_HALF = 0x00000000FFFFFFFFULL;

// XCD partitioning: 4 XCDs, KV cache partitioned by head groups
constexpr int NUM_XCD = 4;

// ============================================================================
// Kernel declarations
// ============================================================================

// Flash Attention forward (prefill) - tiled online softmax
__global__ void flash_attn_forward_kernel(
    const __hip_bfloat16* __restrict__ Q,   // [total_q, num_heads, head_dim]
    const __hip_bfloat16* __restrict__ K,   // [total_k, num_heads, head_dim]
    const __hip_bfloat16* __restrict__ V,   // [total_k, num_heads, head_dim]
    __hip_bfloat16* __restrict__ Out,       // [total_q, num_heads, head_dim]
    int total_q, int total_k, int num_heads, int head_dim,
    float scale
);

// Paged decode attention (single token decode)
// KV cache layout: [num_pages, page_size, num_heads, head_dim]
__global__ void flash_attn_paged_decode_kernel(
    const __hip_bfloat16* __restrict__ q,         // [num_heads, head_dim]
    const __hip_bfloat16* __restrict__ kv_cache,  // [num_pages, page_size, num_heads, head_dim]
    const int* __restrict__ block_table,          // physical page per logical page
    __hip_bfloat16* __restrict__ out,             // [num_heads, head_dim]
    int num_heads, int head_dim, int seq_len,
    float scale, int page_size
);

// Host launchers
hipError_t launch_flash_attn_forward(
    const __hip_bfloat16* Q, const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* Out, int total_q, int total_k, int num_heads, int head_dim,
    float scale, hipStream_t stream = 0
);

hipError_t launch_flash_attn_paged_decode(
    const __hip_bfloat16* q, const __hip_bfloat16* kv_cache,
    const int* block_table, __hip_bfloat16* out,
    int num_heads, int head_dim, int seq_len,
    float scale, int page_size, hipStream_t stream = 0
);

// HIP Graph capture wrapper for paged decode
struct DecodeGraph {
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    hipStream_t stream = nullptr;
    bool captured = false;

    hipError_t capture(
        const __hip_bfloat16* q, const __hip_bfloat16* kv_cache, const int* block_table,
        __hip_bfloat16* out, int num_heads, int head_dim, int seq_len,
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
    int num_xcd;              // 4 for MI300X
    bool use_dpp;             // use DPP lane exchanges
    bool use_graph;           // use HIP Graphs for decode
    bool use_infinity_cache;  // hint to use Infinity Cache for KV
};

// Tile structure:
//   - Forward (prefill): Block(256 threads) computes FA_BLOCK_M (16) Q rows
//     across KV tiles of FA_BLOCK_N (64) cols, chunked in FA_BLOCK_HEAD_DIM (32) strips.
//     16 threads cooperate per Q row, reducing QK^T via wave64 DPP shuffles.
//   - Paged decode: 4 wavefronts per head stream paged KV blocks via block_table,
//     reducing softmax across warps and optionally replaying via HIP Graphs.

} // namespace nexus::cdna3
