// NexusLLM Forward-Only Quantized CUDA/PTX Kernels (SM 8.9 Ada Lovelace & SM 8.6+)
// Driver-API PTX architecture (no cudart/nvcc required at runtime).
// Covers Q8_0 (int8 __dp4a), MXFP4 (branchless prmt.b32 E2M1/E8M0 MoE top-k), F32 router,
// 1-pass register-cached Gated DeltaNet recurrence, GQA QK-Norm + partial NeoX RoPE + KV cache
// (device-pointer pos/seq_len for CUDA Graph capture), fused RMSNorm+Q8_1, warp router/argmax.

#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// 36-byte aligned Q8_1 quantized activation block for __dp4a GEMVs
struct __align__(4) BlockQ8_1 {
    float d;
    int8_t qs[32];
};

__device__ __forceinline__ int load_i8x4_u16(const uint8_t* p) {
    uint16_t lo = *reinterpret_cast<const uint16_t*>(p);
    uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
    return static_cast<int>(lo) | (static_cast<int>(hi) << 16);
}

__device__ __forceinline__ float e8m0_to_fp32_half_dev(uint8_t x) {
    uint32_t bits;
    if (x < 2U) {
        bits = (0x00200000U << x);
    } else {
        bits = (static_cast<uint32_t>(x - 1U) << 23);
    }
    return __uint_as_float(bits);
}

// Branchless 4-nibble MXFP4 -> packed signed int8x4 via hardware PRMT.B32 (__byte_perm).
// Exact 2x-scaled E2M1 integers matching GGML kvalues_mxfp4:
//   +mag: {0, 1, 2, 3, 4, 6, 8, 12}  -> 0x03020100U, 0x0C080604U
//   -mag: {0,-1,-2,-3,-4,-6,-8,-12}  -> 0xFDFEFF00U, 0xF4F8FAFCU (handles -0 -> 0 cleanly!)
__device__ __forceinline__ int pack_mxfp4_i8x4(uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3) {
    uint32_t sel = (n0 & 7U) | ((n1 & 7U) << 4) | ((n2 & 7U) << 8) | ((n3 & 7U) << 12);
    uint32_t pos4 = __byte_perm(0x03020100U, 0x0C080604U, sel);
    uint32_t neg4 = __byte_perm(0xFDFEFF00U, 0xF4F8FAFCU, sel);
    uint32_t s = ((n0 & 8U) >> 3)
               | (((n1 & 8U) >> 3) << 8)
               | (((n2 & 8U) >> 3) << 16)
               | (((n3 & 8U) >> 3) << 24);
    uint32_t neg_mask = s * 0xFFU;
    return static_cast<int>((pos4 & ~neg_mask) | (neg4 & neg_mask));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFU, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFU, v, off));
    }
    return v;
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_dev(float x) {
    return x * sigmoid_dev(x);
}

__device__ __forceinline__ float softplus_dev(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float dot_mxfp4_q8_1_block(const uint8_t* blk, const BlockQ8_1& xb) {
    const float w_scale = e8m0_to_fp32_half_dev(blk[0]);
    const uint8_t* qs = blk + 1;
    const int* xq = reinterpret_cast<const int*>(xb.qs);

    // Note: GGML MXFP4 stores low nibbles at [0..15] and high nibbles at [16..31]
    int sumi = 0;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int i = g * 4;
        uint32_t r0 = qs[i + 0], r1 = qs[i + 1], r2 = qs[i + 2], r3 = qs[i + 3];
        int w_lo = pack_mxfp4_i8x4(r0,      r1,      r2,      r3);
        int w_hi = pack_mxfp4_i8x4(r0 >> 4, r1 >> 4, r2 >> 4, r3 >> 4);
        sumi = __dp4a(w_lo, xq[g],     sumi);
        sumi = __dp4a(w_hi, xq[g + 4], sumi);
    }
    return (w_scale * xb.d) * static_cast<float>(sumi);
}

__device__ __forceinline__ float dot_q8_0_q8_1_block(const uint8_t* blk, const BlockQ8_1& xb) {
    uint16_t d16 = *reinterpret_cast<const uint16_t*>(blk);
    float w_scale = __half2float(__ushort_as_half(d16));
    const uint8_t* qs = blk + 2;
    const int* xq = reinterpret_cast<const int*>(xb.qs);
    int sumi = 0;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int w4 = load_i8x4_u16(qs + g * 4);
        sumi = __dp4a(w4, xq[g], sumi);
    }
    return (w_scale * xb.d) * static_cast<float>(sumi);
}

extern "C" {

// ----------------------------------------------------------------------------
// 1. Quantize FP32 activation vector [K] -> Q8_1 blocks [K / 32]
//    Launch: grid = (nb + 7) / 8, block = (32, 8) -> 1 warp per 32-element block
// ----------------------------------------------------------------------------
__global__ void quantize_f32_to_q8_1_kernel(
    const float* __restrict__ x,
    BlockQ8_1* __restrict__ out,
    uint32_t nb
) {
    uint32_t b = blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= nb) return;
    uint32_t lane = threadIdx.x;
    float v = x[b * 32U + lane];
    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFU, amax, 0);
    float d = amax / 127.0f;
    float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    out[b].qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) out[b].d = d;
}

// ----------------------------------------------------------------------------
// 2. Q8_0 x Q8_1 Warp-Cooperative GEMV (1 warp per 2 rows -> 2x x_q8 reuse!)
//    y[r] = W[r, :] . x   (add_to_y=1 does y[r] += W[r, :] . x)
//    Launch: grid = (rows + 7) / 8, block = (32, 4)
// ----------------------------------------------------------------------------
__global__ void q8_0_q8_1_gemv_f32_kernel(
    const uint8_t* __restrict__ W_q8,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nb,
    uint32_t add_to_y
) {
    uint32_t row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 2U;
    if (row0 >= rows) return;
    uint32_t lane = threadIdx.x;
    const size_t row_bytes = static_cast<size_t>(nb) * 34ULL;
    const uint8_t* w0 = W_q8 + static_cast<size_t>(row0) * row_bytes;
    const bool has_r1 = (row0 + 1U < rows);
    const uint8_t* w1 = has_r1 ? (w0 + row_bytes) : w0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32U) {
        BlockQ8_1 xb = x_q8[b];
        size_t off = static_cast<size_t>(b) * 34ULL;
        acc0 += dot_q8_0_q8_1_block(w0 + off, xb);
        if (has_r1) acc1 += dot_q8_0_q8_1_block(w1 + off, xb);
    }
    acc0 = warp_reduce_sum(acc0);
    if (has_r1) acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        if (add_to_y) {
            y[row0] += acc0;
            if (has_r1) y[row0 + 1U] += acc1;
        } else {
            y[row0] = acc0;
            if (has_r1) y[row0 + 1U] = acc1;
        }
    }
}

// ----------------------------------------------------------------------------
// 3. F32 Warp-Cooperative GEMV (1 warp/row, 4 warps/block) — for MoE router
// ----------------------------------------------------------------------------
__global__ void f32_gemv_f32_kernel(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    uint32_t lane = threadIdx.x;
    const float* w_row = W + static_cast<size_t>(row) * cols;
    float acc = 0.0f;
    for (uint32_t c = lane; c < cols; c += 32U) {
        acc = fmaf(w_row[c], x[c], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// ----------------------------------------------------------------------------
// 4. Residual Add + RMSNorm / Standalone RMSNorm (block=256, grid=1)
// ----------------------------------------------------------------------------
__global__ void rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ delta,      // nullable; if non-null: out_x = x + delta
    const float* __restrict__ weight,
    float* __restrict__ out_x,            // nullable
    float* __restrict__ out_norm,
    uint32_t dim,
    float eps
) {
    __shared__ float s_sum[8];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31U;
    uint32_t warp = tid >> 5;

    float local_ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = delta ? (x[i] + delta[i]) : x[i];
        if (out_x) out_x[i] = v;
        local_ss = fmaf(v, v, local_ss);
    }
    local_ss = warp_reduce_sum(local_ss);
    if (lane == 0) s_sum[warp] = local_ss;
    __syncthreads();

    if (warp == 0) {
        float total_ss = (lane < 8U) ? s_sum[lane] : 0.0f;
        total_ss = warp_reduce_sum(total_ss);
        if (lane == 0) s_sum[0] = rsqrtf((total_ss / static_cast<float>(dim)) + eps);
    }
    __syncthreads();

    float inv = s_sum[0];
    const float* src = out_x ? out_x : x;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out_norm[i] = src[i] * inv * weight[i];
    }
}

// ----------------------------------------------------------------------------
// 4b. Fused (optional Residual Add) + RMSNorm + Quantize Q8_1 in ONE launch!
//     Eliminates a full global R/W pass and ~80 kernel launches per token.
//     Launch: grid = 1, block = 256 (dim must be a multiple of 32).
// ----------------------------------------------------------------------------
__global__ void rmsnorm_quant_q8_1_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ delta,      // nullable
    const float* __restrict__ weight,
    float* __restrict__ out_x,            // nullable
    float* __restrict__ out_norm,         // nullable
    BlockQ8_1* __restrict__ out_q8,
    uint32_t dim,
    float eps
) {
    __shared__ float s_sum[8];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31U;
    uint32_t warp = tid >> 5;

    float local_ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = delta ? (x[i] + delta[i]) : x[i];
        if (out_x) out_x[i] = v;
        local_ss = fmaf(v, v, local_ss);
    }
    local_ss = warp_reduce_sum(local_ss);
    if (lane == 0) s_sum[warp] = local_ss;
    __syncthreads();

    if (warp == 0) {
        float total_ss = (lane < 8U) ? s_sum[lane] : 0.0f;
        total_ss = warp_reduce_sum(total_ss);
        if (lane == 0) s_sum[0] = rsqrtf((total_ss / static_cast<float>(dim)) + eps);
    }
    __syncthreads();

    float inv = s_sum[0];
    const float* src = out_x ? out_x : x;
    uint32_t nb = dim >> 5;
    for (uint32_t b = warp; b < nb; b += 8U) {
        uint32_t idx = b * 32U + lane;
        float v = src[idx] * inv * weight[idx];
        if (out_norm) out_norm[idx] = v;
        float amax = warp_reduce_max(fabsf(v));
        amax = __shfl_sync(0xFFFFFFFFU, amax, 0);
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out_q8[b].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) out_q8[b].d = d;
    }
}

// ----------------------------------------------------------------------------
// 5. Gated DeltaNet: O(1) Persistent Conv1D (k=4) + SiLU step
//    conv_hist layout: [conv_dim, 3] (oldest -> newest)
//    Launch: grid = (conv_dim + 255) / 256, block = 256
// ----------------------------------------------------------------------------
__global__ void gdn_conv1d_silu_step_kernel(
    const float* __restrict__ qkv_mixed,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_hist,
    float* __restrict__ qkv_conv,
    uint32_t conv_dim
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float* h = conv_hist + static_cast<size_t>(c) * 3U;
    const float* w = conv_w + static_cast<size_t>(c) * 4U;
    float x_cur = qkv_mixed[c];
    float h0 = h[0], h1 = h[1], h2 = h[2];
    float acc = h0 * w[0] + h1 * w[1] + h2 * w[2] + x_cur * w[3];
    h[0] = h1;
    h[1] = h2;
    h[2] = x_cur;
    qkv_conv[c] = silu_dev(acc);
}

// ----------------------------------------------------------------------------
// 6. Gated DeltaNet: L2-Normalize Q and K heads
//    Launch: grid = n_kh (16), block = 32
// ----------------------------------------------------------------------------
__global__ void gdn_l2norm_qk_kernel(
    const float* __restrict__ qkv_conv,
    float* __restrict__ q_norm,
    float* __restrict__ k_norm,
    uint32_t n_kh,
    uint32_t hk,
    float q_scale
) {
    uint32_t kh = blockIdx.x;
    if (kh >= n_kh) return;
    uint32_t lane = threadIdx.x;
    const float* q_src = qkv_conv + kh * hk;
    const float* k_src = qkv_conv + n_kh * hk + kh * hk;
    float* q_dst = q_norm + kh * hk;
    float* k_dst = k_norm + kh * hk;

    float sq = 0.0f, sk = 0.0f;
    for (uint32_t d = lane; d < hk; d += 32U) {
        float qv = q_src[d];
        float kv = k_src[d];
        sq = fmaf(qv, qv, sq);
        sk = fmaf(kv, kv, sk);
    }
    sq = __shfl_sync(0xFFFFFFFFU, warp_reduce_sum(sq), 0);
    sk = __shfl_sync(0xFFFFFFFFU, warp_reduce_sum(sk), 0);
    float inv_q = rsqrtf(sq + 1e-6f) * q_scale;
    float inv_k = rsqrtf(sk + 1e-6f);
    for (uint32_t d = lane; d < hk; d += 32U) {
        q_dst[d] = q_src[d] * inv_q;
        k_dst[d] = k_src[d] * inv_k;
    }
}

// ----------------------------------------------------------------------------
// 7. Gated DeltaNet: 1-PASS Register-Cached Persistent-State Recurrent Step
//    Cuts global memory traffic in HALF vs 2-pass!
//    8 row-slices (ty=0..7) x 128 coalesced cols (tx=0..127) = 1024 threads/head.
//    Each thread keeps s_reg[16] (for hk=128) in registers: 0 spills, 1 R + 1 W!
//    GGUF tiled head order: kh = hv % n_kh!
//    Launch: grid = n_vh (32), block = (hv_dim=128, 8)
// ----------------------------------------------------------------------------
__global__ void gdn_recurrent_step_kernel(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ vt,
    const float* __restrict__ z_gate,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_nw,
    float* __restrict__ ssm_state,
    float* __restrict__ out_buf,
    uint32_t n_kh,
    uint32_t n_vh,
    uint32_t hk,
    uint32_t hv_dim,
    float rms_eps
) {
    uint32_t hv = blockIdx.x;
    uint32_t j = threadIdx.x;    // 0..127 (coalesced!)
    uint32_t ty = threadIdx.y;   // 0..7 (row slice)
    if (hv >= n_vh || j >= hv_dim) return;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_kv[8][128];
    __shared__ float s_out[8][128];
    __shared__ float s_red[4];

    uint32_t kh = hv % n_kh; // GGUF tiled order
    if (ty == 0 && j < hk) {
        s_q[j] = q_norm[kh * hk + j];
        s_k[j] = k_norm[kh * hk + j];
    }
    __syncthreads();

    float beta = sigmoid_dev(beta_raw[hv]);
    float sp = softplus_dev(alpha_raw[hv] + dt_bias[hv]);
    float decay = __expf(ssm_a[hv] * sp);

    float* S = ssm_state + static_cast<size_t>(hv) * hk * hv_dim;
    const uint32_t rows_per_slice = (hk + 7U) >> 3;
    const uint32_t i0 = ty * rows_per_slice;

    if (hk == 128U) {
        float s_reg[16];
        float kv_part = 0.0f;
        #pragma unroll
        for (uint32_t t = 0; t < 16U; ++t) {
            uint32_t i = i0 + t;
            float sv = S[i * hv_dim + j] * decay;
            s_reg[t] = sv;
            kv_part = fmaf(sv, s_k[i], kv_part);
        }
        s_kv[ty][j] = kv_part;
        __syncthreads();

        float kv_mem = (s_kv[0][j] + s_kv[1][j]) + (s_kv[2][j] + s_kv[3][j])
                     + (s_kv[4][j] + s_kv[5][j]) + (s_kv[6][j] + s_kv[7][j]);
        float delta = (vt[hv * hv_dim + j] - kv_mem) * beta;

        float out_part = 0.0f;
        #pragma unroll
        for (uint32_t t = 0; t < 16U; ++t) {
            uint32_t i = i0 + t;
            float sv = fmaf(s_k[i], delta, s_reg[t]);
            S[i * hv_dim + j] = sv;
            out_part = fmaf(sv, s_q[i], out_part);
        }
        s_out[ty][j] = out_part;
    } else {
        uint32_t i1 = i0 + rows_per_slice;
        if (i1 > hk) i1 = hk;
        float kv_part = 0.0f;
        for (uint32_t i = i0; i < i1; ++i) {
            float sv = S[i * hv_dim + j] * decay;
            S[i * hv_dim + j] = sv;
            kv_part = fmaf(sv, s_k[i], kv_part);
        }
        s_kv[ty][j] = kv_part;
        __syncthreads();

        float kv_mem = (s_kv[0][j] + s_kv[1][j]) + (s_kv[2][j] + s_kv[3][j])
                     + (s_kv[4][j] + s_kv[5][j]) + (s_kv[6][j] + s_kv[7][j]);
        float delta = (vt[hv * hv_dim + j] - kv_mem) * beta;

        float out_part = 0.0f;
        for (uint32_t i = i0; i < i1; ++i) {
            float sv = fmaf(s_k[i], delta, S[i * hv_dim + j]);
            S[i * hv_dim + j] = sv;
            out_part = fmaf(sv, s_q[i], out_part);
        }
        s_out[ty][j] = out_part;
    }
    __syncthreads();

    float out_v = 0.0f;
    if (ty == 0) {
        out_v = (s_out[0][j] + s_out[1][j]) + (s_out[2][j] + s_out[3][j])
              + (s_out[4][j] + s_out[5][j]) + (s_out[6][j] + s_out[7][j]);
        float ss = warp_reduce_sum(out_v * out_v);
        if ((j & 31U) == 0U) s_red[j >> 5] = ss;
    }
    __syncthreads();

    if (ty == 0 && j < 32U) {
        float tot = (j < 4U) ? s_red[j] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (j == 0U) s_red[0] = rsqrtf((tot / static_cast<float>(hv_dim)) + rms_eps);
    }
    __syncthreads();

    if (ty == 0) {
        float normed = out_v * s_red[0] * ssm_nw[j];
        float z = z_gate[hv * hv_dim + j];
        out_buf[hv * hv_dim + j] = normed * silu_dev(z);
    }
}

// ----------------------------------------------------------------------------
// 8. GQA Q/K RMSNorm + Partial NeoX RoPE + KV Cache Write
//    Reads pos from device pointer d_pos_seq[0] so CUDA Graph captures cleanly!
//    Launch: grid = nh + nkv (18), block = 256 (hd)
// ----------------------------------------------------------------------------
__global__ void gqa_qknorm_rope_kv_write_kernel(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ qn_w,
    const float* __restrict__ kn_w,
    float* __restrict__ q_normed,
    float* __restrict__ gate_out,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const uint32_t* __restrict__ d_pos_seq,
    uint32_t max_ctx,
    uint32_t nh,
    uint32_t nkv,
    uint32_t hd,
    uint32_t rope_dim,
    float rope_base,
    float rms_eps
) {
    uint32_t bid = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (d >= hd) return;

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    uint32_t pos = d_pos_seq[0];
    bool is_q = (bid < nh);
    uint32_t h = is_q ? bid : (bid - nh);
    if (!is_q && h >= nkv) return;

    float val = is_q ? q_full[static_cast<size_t>(h) * (hd * 2U) + d]
                     : k_in[static_cast<size_t>(h) * hd + d];
    if (is_q) {
        gate_out[static_cast<size_t>(h) * hd + d] = q_full[static_cast<size_t>(h) * (hd * 2U) + hd + d];
    } else {
        v_cache[(static_cast<size_t>(h) * max_ctx + pos) * hd + d] = v_in[static_cast<size_t>(h) * hd + d];
    }

    float ss = warp_reduce_sum(val * val);
    uint32_t lane = d & 31U;
    uint32_t warp = d >> 5;
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8U) ? s_red[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf((tot / static_cast<float>(hd)) + rms_eps);
    }
    __syncthreads();

    float nw = is_q ? qn_w[d] : kn_w[d];
    s_vec[d] = val * s_red[0] * nw;
    __syncthreads();

    uint32_t half_rot = rope_dim >> 1;
    float out_v = s_vec[d];
    if (d < half_rot) {
        float inv_freq = powf(rope_base, -static_cast<float>(2U * d) / static_cast<float>(rope_dim));
        float theta = static_cast<float>(pos) * inv_freq;
        float c = cosf(theta), s = sinf(theta);
        out_v = s_vec[d] * c - s_vec[d + half_rot] * s;
    } else if (d < rope_dim) {
        uint32_t d0 = d - half_rot;
        float inv_freq = powf(rope_base, -static_cast<float>(2U * d0) / static_cast<float>(rope_dim));
        float theta = static_cast<float>(pos) * inv_freq;
        float c = cosf(theta), s = sinf(theta);
        out_v = s_vec[d] * c + s_vec[d0] * s;
    }

    if (is_q) {
        q_normed[static_cast<size_t>(h) * hd + d] = out_v;
    } else {
        k_cache[(static_cast<size_t>(h) * max_ctx + pos) * hd + d] = out_v;
    }
}

// ----------------------------------------------------------------------------
// 9. GQA Causal Decode Attention (Online Softmax) + Sigmoid Q-Gate Multiply
//    Reads seq_len from device pointer d_pos_seq[1] for CUDA Graph capture!
//    Launch: grid = nh (16), block = 256 (hd)
// ----------------------------------------------------------------------------
__global__ void gqa_decode_attn_gate_kernel(
    const float* __restrict__ q_normed,
    const float* __restrict__ gate_in,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out_buf,
    const uint32_t* __restrict__ d_pos_seq,
    uint32_t max_ctx,
    uint32_t nh,
    uint32_t nkv,
    uint32_t hd
) {
    uint32_t h = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (h >= nh || d >= hd) return;

    __shared__ float s_red[8];
    uint32_t seq_len = d_pos_seq[1];
    uint32_t g_rep = nh / nkv;
    uint32_t kvh = h / g_rep;
    const float scale = rsqrtf(static_cast<float>(hd));

    float qd = q_normed[static_cast<size_t>(h) * hd + d];
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    uint32_t lane = d & 31U;
    uint32_t warp = d >> 5;
    const float* kc_base = k_cache + static_cast<size_t>(kvh) * max_ctx * hd;
    const float* vc_base = v_cache + static_cast<size_t>(kvh) * max_ctx * hd;

    for (uint32_t t = 0; t < seq_len; ++t) {
        float kv = kc_base[static_cast<size_t>(t) * hd + d];
        float dot = warp_reduce_sum(qd * kv);
        if (lane == 0) s_red[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8U) ? s_red[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_red[0] = tot * scale;
        }
        __syncthreads();

        float s = s_red[0];
        __syncthreads();
        float m_new = fmaxf(m, s);
        float alpha = __expf(m - m_new);
        float beta = __expf(s - m_new);
        l = l * alpha + beta;
        m = m_new;
        acc = fmaf(beta, vc_base[static_cast<size_t>(t) * hd + d], acc * alpha);
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float gate = sigmoid_dev(gate_in[static_cast<size_t>(h) * hd + d]);
    out_buf[static_cast<size_t>(h) * hd + d] = (acc * inv_l) * gate;
}

// ----------------------------------------------------------------------------
// 10. Warp-Parallel MoE Softmax + Top-K Selection + Renormalization
//     Launch: grid = 1, block = 32 (1 warp, 0 local stack frame!)
// ----------------------------------------------------------------------------
__global__ void moe_router_topk_softmax_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    uint32_t E,
    uint32_t K
) {
    if (blockIdx.x != 0) return;
    __shared__ float probs[256];
    __shared__ uint32_t used[256];
    uint32_t lane = threadIdx.x;

    float ml = -1e38f;
    for (uint32_t e = lane; e < E; e += 32U) {
        ml = fmaxf(ml, logits[e]);
    }
    ml = __shfl_sync(0xFFFFFFFFU, warp_reduce_max(ml), 0);

    float se = 0.0f;
    for (uint32_t e = lane; e < E; e += 32U) {
        float p = __expf(logits[e] - ml);
        probs[e] = p;
        used[e] = 0U;
        se += p;
    }
    se = __shfl_sync(0xFFFFFFFFU, warp_reduce_sum(se), 0);
    float inv_s = 1.0f / fmaxf(1e-12f, se);
    for (uint32_t e = lane; e < E; e += 32U) probs[e] *= inv_s;
    __syncwarp();

    float sum_top = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        float best_p = -1.0f;
        uint32_t best_e = 0U;
        for (uint32_t e = lane; e < E; e += 32U) {
            if (!used[e] && probs[e] > best_p) {
                best_p = probs[e];
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float op = __shfl_down_sync(0xFFFFFFFFU, best_p, off);
            uint32_t oe = __shfl_down_sync(0xFFFFFFFFU, best_e, off);
            if (op > best_p || (op == best_p && oe < best_e)) {
                best_p = op;
                best_e = oe;
            }
        }
        if (lane == 0) {
            used[best_e] = 1U;
            topk_ids[k] = best_e;
            topk_w[k] = best_p;
            sum_top += best_p;
        }
        __syncwarp();
    }
    if (lane == 0) {
        float inv_top = 1.0f / fmaxf(1e-12f, sum_top);
        for (uint32_t k = 0; k < K; ++k) topk_w[k] *= inv_top;
    }
}

// ----------------------------------------------------------------------------
// 11. Fused Shared-Expert SwiGLU + Gated Add
// ----------------------------------------------------------------------------
__global__ void fused_swiglu_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = silu_dev(gate[i]) * up[i];
}

__global__ void shared_expert_gate_add_kernel(
    const float* __restrict__ post_norm,
    const float* __restrict__ sh_gate_w,
    const float* __restrict__ sh_out,
    float* __restrict__ y_accum,
    uint32_t dim
) {
    __shared__ float s_sum[8];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31U;
    uint32_t warp = tid >> 5;
    float acc = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        acc = fmaf(post_norm[i], sh_gate_w[i], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_sum[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8U) ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_sum[0] = sigmoid_dev(tot);
    }
    __syncthreads();
    float sg = s_sum[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        y_accum[i] += sg * sh_out[i];
    }
}

// ----------------------------------------------------------------------------
// 12. Fused MXFP4 MoE Top-K Gate + Up + SwiGLU (ONE launch for all K experts!)
//     Launch: grid = ((inter_dim + 3) / 4, top_k), block = (32, 4)
// ----------------------------------------------------------------------------
__global__ void mxfp4_moe_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ W_gate_exps,
    const uint8_t* __restrict__ W_up_exps,
    const uint32_t* __restrict__ topk_ids,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ expert_swi,
    uint32_t inter_dim,
    uint32_t nb_h,
    uint64_t expert_stride_bytes
) {
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    uint32_t k_slot = blockIdx.y;
    if (row >= inter_dim) return;
    uint32_t lane = threadIdx.x;
    uint32_t eid = topk_ids[k_slot];

    const size_t row_bytes = static_cast<size_t>(nb_h) * 17ULL;
    const uint8_t* g_row = W_gate_exps + static_cast<size_t>(eid) * expert_stride_bytes + static_cast<size_t>(row) * row_bytes;
    const uint8_t* u_row = W_up_exps   + static_cast<size_t>(eid) * expert_stride_bytes + static_cast<size_t>(row) * row_bytes;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t b = lane; b < nb_h; b += 32U) {
        BlockQ8_1 xb = x_q8[b];
        acc_g += dot_mxfp4_q8_1_block(g_row + static_cast<size_t>(b) * 17ULL, xb);
        acc_u += dot_mxfp4_q8_1_block(u_row + static_cast<size_t>(b) * 17ULL, xb);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        expert_swi[static_cast<size_t>(k_slot) * inter_dim + row] = silu_dev(acc_g) * acc_u;
    }
}

// ----------------------------------------------------------------------------
// 14. Fused MXFP4 MoE Top-K Down + Weighted Sum + Residual Add (ZERO atomics!)
//     Half-warp (16 lanes/row) keeps 100% lane occupancy for nb_i=16 (inter=512)!
//     Launch: grid = (hidden_dim + 7) / 8, block = (32, 4)
// ----------------------------------------------------------------------------
__global__ void mxfp4_moe_down_weighted_add_kernel(
    const uint8_t* __restrict__ W_down_exps,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const BlockQ8_1* __restrict__ expert_swi_q8,
    float* __restrict__ y_accum,
    uint32_t hidden_dim,
    uint32_t nb_i,
    uint32_t top_k,
    uint64_t expert_stride_bytes
) {
    uint32_t lane = threadIdx.x;
    uint32_t sub = lane >> 4;
    uint32_t sub_lane = lane & 15U;
    uint32_t row = (blockIdx.x * blockDim.y + threadIdx.y) * 2U + sub;
    if (row >= hidden_dim) return;
    const size_t row_bytes = static_cast<size_t>(nb_i) * 17ULL;

    float total = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
        uint32_t eid = topk_ids[k];
        float w = topk_w[k];
        const uint8_t* d_row = W_down_exps + static_cast<size_t>(eid) * expert_stride_bytes + static_cast<size_t>(row) * row_bytes;
        const BlockQ8_1* xk = expert_swi_q8 + static_cast<size_t>(k) * nb_i;
        float acc = 0.0f;
        for (uint32_t b = sub_lane; b < nb_i; b += 16U) {
            acc += dot_mxfp4_q8_1_block(d_row + static_cast<size_t>(b) * 17ULL, xk[b]);
        }
        total = fmaf(w, acc, total);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        total += __shfl_down_sync(0xFFFFFFFFU, total, off, 16);
    }
    if (sub_lane == 0) y_accum[row] += total;
}

// ----------------------------------------------------------------------------
// 15. Fast GPU Argmax (stage 1: 256 blocks; stage 2: 1 warp -> 4 bytes D2H!)
// ----------------------------------------------------------------------------
__global__ void argmax_stage1_kernel(
    const float* __restrict__ logits,
    uint32_t n,
    float* __restrict__ part_vals,
    uint32_t* __restrict__ part_ids
) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_id[8];

    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    float best_v = -1e38f;
    uint32_t best_i = 0;
    for (uint32_t i = bid * blockDim.x + tid; i < n; i += stride) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFU, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFU, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    uint32_t lane = tid & 31U;
    uint32_t warp = tid >> 5;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_id[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8U) ? s_val[lane] : -1e38f;
        uint32_t bi = (lane < 8U) ? s_id[lane] : 0xFFFFFFFFU;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFU, bv, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFU, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            part_vals[bid] = bv;
            part_ids[bid] = bi;
        }
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ part_vals,
    const uint32_t* __restrict__ part_ids,
    uint32_t count,
    uint32_t* __restrict__ out_token
) {
    if (blockIdx.x != 0) return;
    uint32_t lane = threadIdx.x;
    float bv = -1e38f;
    uint32_t bi = 0xFFFFFFFFU;
    for (uint32_t i = lane; i < count; i += 32U) {
        float v = part_vals[i];
        uint32_t id = part_ids[i];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFU, bv, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFU, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) *out_token = bi;
}

__global__ void vec_add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

} // extern "C"
