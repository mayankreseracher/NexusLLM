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

namespace nexus::cdna3 {

// ============================================================================
// Fused memory-bound kernels for CDNA3 (MI300X)
// Target: saturate 5.3 TB/s HBM3 bandwidth
// Kernels: RMSNorm, RoPE, residual add, sampling
// ============================================================================

// RMSNorm: per-row y = x / sqrt(mean(x^2) + eps) * weight
__global__ void rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ y,
    int num_elements, int hidden_dim,
    float eps
);

// Fused: RMSNorm + residual add: y = rmsnorm(x) + residual
__global__ void rmsnorm_residual_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ residual,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ y,
    int num_elements, int hidden_dim,
    float eps
);

// RoPE: rotate pairs (x[2i], x[2i+1]) by angle = position * freq
__global__ void rope_kernel(
    __hip_bfloat16* __restrict__ x,
    int num_tokens, int num_heads, int head_dim,
    float theta_base, int max_seq_len
);

// Fused: RoPE + residual add: x = rope(x) + residual
__global__ void rope_residual_kernel(
    __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ residual,
    int num_tokens, int num_heads, int head_dim,
    float theta_base, int max_seq_len
);

// Fused: residual add only: y = x + residual
__global__ void residual_add_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ residual,
    __hip_bfloat16* __restrict__ y,
    int num_elements
);

// Sampling: top-k + top-p + temperature + argmax
// Returns sampled token indices
__global__ void sampling_kernel(
    const float* __restrict__ logits,
    int* __restrict__ sampled_tokens,
    int num_tokens, int vocab_size,
    float temperature, float top_p, int top_k,
    unsigned int* __restrict__ rng_state
);

// ============================================================================
// Host launchers
// ============================================================================

hipError_t launch_rmsnorm(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, __hip_bfloat16* y,
    int num_elements, int hidden_dim, float eps, hipStream_t stream = 0
);

hipError_t launch_rmsnorm_residual(
    const __hip_bfloat16* x, const __hip_bfloat16* residual,
    const __hip_bfloat16* weight, __hip_bfloat16* y,
    int num_elements, int hidden_dim, float eps, hipStream_t stream = 0
);

hipError_t launch_rope(
    __hip_bfloat16* x, int num_tokens, int num_heads, int head_dim,
    float theta_base, int max_seq_len, hipStream_t stream = 0
);

hipError_t launch_rope_residual(
    __hip_bfloat16* x, const __hip_bfloat16* residual,
    int num_tokens, int num_heads, int head_dim,
    float theta_base, int max_seq_len, hipStream_t stream = 0
);

hipError_t launch_residual_add(
    const __hip_bfloat16* x, const __hip_bfloat16* residual, __hip_bfloat16* y,
    int num_elements, hipStream_t stream = 0
);

hipError_t launch_sampling(
    const float* logits, int* sampled_tokens,
    int num_tokens, int vocab_size,
    float temperature, float top_p, int top_k,
    unsigned int* rng_state, hipStream_t stream = 0
);

// ============================================================================
// Config
// ============================================================================

struct FusedOpsConfig {
    int block_size;           // 256 default
    int elements_per_thread;  // 4 for bandwidth saturation
    bool use_vector_load;     // use 128-bit loads
    bool use_l1_hint;         // L1 cache hint for streaming
};

// Tile structure:
//   - Block(256 threads), each thread processes 8 elements (1x128-bit load)
//   - Vector loads: 128-bit = 8 BF16 = 16 bytes per instruction
//   - 256 threads * 16 bytes = 4KB per wave = 32 cache lines
//   - Streaming store hint to bypass L1 for write-only outputs

} // namespace nexus::cdna3
