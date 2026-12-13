#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace nexus::cdna3 {

// ============================================================================
// Fused memory-bound kernels for CDNA3 (MI300X)
// Target: saturate 5.3 TB/s HBM3 bandwidth
// Kernels: RMSNorm, RoPE, residual add, sampling
// ============================================================================

// RMSNorm: y = alpha * x / sqrt(mean(x^2) + eps) * weight + bias
__global__ void rmsnorm_kernel(
    const hip_bf16* __restrict__ x,
    const hip_bf16* __restrict__ weight,
    hip_bf16* __restrict__ y,
    int num_elements, int hidden_dim,
    float eps
);

// Fused: RMSNorm + residual add: y = rmsnorm(x) + residual
__global__ void rmsnorm_residual_kernel(
    const hip_bf16* __restrict__ x,
    const hip_bf16* __restrict__ residual,
    const hip_bf16* __restrict__ weight,
    hip_bf16* __restrict__ y,
    int num_elements, int hidden_dim,
    float eps
);

// RoPE: rotate pairs of elements by angle = position * freq
__global__ void rope_kernel(
    hip_bf16* __restrict__ x,
    int num_tokens, int num_heads, int head_dim,
    float theta_base, int max_seq_len
);

// Fused: RoPE + residual add
__global__ void rope_residual_kernel(
    hip_bf1d* __restrict__ x,
    const hip_bf16* __restrict__ residual,
    int num_tokens, int num_heads, int head_dim,
    float theta_base, int max_seq_len
);

// Fused: residual add only: y = x + residual
__global__ void residual_add_kernel(
    const hip_bf16* __restrict__ x,
    const hip_bf16* __restrict__ residual,
    hip_bf16* __restrict__ y,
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
// Config
// ============================================================================

struct FusedOpsConfig {
    int block_size;           // 256 default
    int elements_per_thread;  // 4 for bandwidth saturation
    bool use_vector_load;     // use 128-bit loads
    bool use_l1_hint;         // L1 cache hint for streaming
};

// Tile structure:
//   - Block(256 threads), each thread processes 8 elements (4x128-bit loads)
//   - Vector loads: 128-bit = 8 BF16 = 16 bytes per instruction
//   - 256 threads * 16 bytes = 4KB per wave = 32 cache lines
//   - Streaming store hint to bypass L1 for write-only outputs

} // namespace nexus::cdna3
