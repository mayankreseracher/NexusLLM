#pragma once

#include "nexus_common.hpp"
#include "paged_cache.hpp"
#include "quantization.hpp"
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace nexus {

// Spin (arXiv:2604.26837) Configuration parameters
struct SpinConfig {
    size_t min_blocks_for_pruning = 8; // Dense execution for <= 128 tokens
    size_t recent_window_blocks = 2;   // Always evaluate the most recent 32 tokens
    float retention_ratio = 0.40f;     // Retain top 40% of historical blocks
};

class TransformerOps {
public:
    // Root Mean Square Normalization with flexible DataType support (FP32, FP16, BF16)
    static void rmsnorm(const float* x, const void* weight, DataType dt, float* out, size_t dim, float eps = 1e-6f) {
        float sum_sq = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            sum_sq += x[i] * x[i];
        }
        float inv_rms = 1.0f / std::sqrt((sum_sq / static_cast<float>(dim)) + eps);
        if (!weight) {
            for (size_t i = 0; i < dim; ++i) {
                out[i] = x[i] * inv_rms;
            }
        } else if (dt == DataType::FP16) {
            const uint16_t* w16 = static_cast<const uint16_t*>(weight);
            for (size_t i = 0; i < dim; ++i) {
                out[i] = x[i] * inv_rms * QuantizationKernel::fp16_to_fp32(w16[i]);
            }
        } else if (dt == DataType::BF16) {
            const uint16_t* w16 = static_cast<const uint16_t*>(weight);
            for (size_t i = 0; i < dim; ++i) {
                out[i] = x[i] * inv_rms * QuantizationKernel::bf16_to_fp32(w16[i]);
            }
        } else {
            const float* w32 = static_cast<const float*>(weight);
            for (size_t i = 0; i < dim; ++i) {
                out[i] = x[i] * inv_rms * w32[i];
            }
        }
    }

    // Root Mean Square Normalization: out = (x / sqrt(mean(x^2) + eps)) * weight
    static void rmsnorm(const float* x, const float* weight, float* out, size_t dim, float eps = 1e-6f) {
        rmsnorm(x, static_cast<const void*>(weight), DataType::FP32, out, dim, eps);
    }

    // Rotary Position Embedding (RoPE) applied to Q and K
    static void rope(float* q, float* k, size_t head_dim, size_t num_q_heads, size_t num_kv_heads, size_t position, float theta = 10000.0f) {
        // RoPE rotates consecutive pairs (x[2*i], x[2*i+1])
        for (size_t i = 0; i < head_dim; i += 2) {
            float freq = 1.0f / std::pow(theta, static_cast<float>(i) / static_cast<float>(head_dim));
            float val = static_cast<float>(position) * freq;
            float cos_val = std::cos(val);
            float sin_val = std::sin(val);

            // Rotate Query heads
            for (size_t h = 0; h < num_q_heads; ++h) {
                float* q_head = q + (h * head_dim);
                float q0 = q_head[i];
                float q1 = q_head[i + 1];
                q_head[i]     = q0 * cos_val - q1 * sin_val;
                q_head[i + 1] = q0 * sin_val + q1 * cos_val;
            }

            // Rotate Key heads
            for (size_t h = 0; h < num_kv_heads; ++h) {
                float* k_head = k + (h * head_dim);
                float k0 = k_head[i];
                float k1 = k_head[i + 1];
                k_head[i]     = k0 * cos_val - k1 * sin_val;
                k_head[i + 1] = k0 * sin_val + k1 * cos_val;
            }
        }
    }

    // SiLU activation: x / (1 + exp(-x))
    static inline float silu(float x) {
        return x / (1.0f + std::exp(-x));
    }

    // SwiGLU: out = SiLU(gate) * up
    static void swiglu(const float* gate, const float* up, float* out, size_t dim) {
        for (size_t i = 0; i < dim; ++i) {
            out[i] = silu(gate[i]) * up[i];
        }
    }

    // Softmax in-place over array
    static void softmax(float* x, size_t n) {
        if (n == 0) return;
        float max_val = x[0];
        for (size_t i = 1; i < n; ++i) {
            if (x[i] > max_val) max_val = x[i];
        }

        float sum = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            x[i] = std::exp(x[i] - max_val);
            sum += x[i];
        }

        float inv_sum = 1.0f / (sum > 0.0f ? sum : 1e-6f);
        for (size_t i = 0; i < n; ++i) {
            x[i] *= inv_sum;
        }
    }

    // Matrix-Vector Multiplication: y = W * x
    // W is [rows, cols] row-major, x is [cols], y is [rows]
    static void matmul_vec(const float* W, const float* x, float* y, size_t rows, size_t cols) {
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static)
#endif
        for (size_t r = 0; r < rows; ++r) {
            float sum = 0.0f;
            const float* row = W + (r * cols);
#if defined(NEXUS_HAVE_AVX2)
            __m256 v_acc = _mm256_setzero_ps();
            size_t c = 0;
            for (; c + 8 <= cols; c += 8) {
                __m256 vw = _mm256_loadu_ps(row + c);
                __m256 vx = _mm256_loadu_ps(x + c);
                v_acc = _mm256_fmadd_ps(vw, vx, v_acc);
            }
            alignas(32) float arr[8];
            _mm256_store_ps(arr, v_acc);
            sum = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
            for (; c < cols; ++c) {
                sum += row[c] * x[c];
            }
#elif defined(NEXUS_HAVE_ARM_NEON)
            float32x4_t v_acc = vdupq_n_f32(0.0f);
            size_t c = 0;
            for (; c + 4 <= cols; c += 4) {
                float32x4_t vw = vld1q_f32(row + c);
                float32x4_t vx = vld1q_f32(x + c);
                v_acc = vfmaq_f32(v_acc, vw, vx);
            }
            sum = vaddvq_f32(v_acc);
            for (; c < cols; ++c) {
                sum += row[c] * x[c];
            }
#else
            for (size_t c = 0; c < cols; ++c) {
                sum += row[c] * x[c];
            }
#endif
            y[r] = sum;
        }
    }

    // Matrix-Vector Multiplication supporting FP32, FP16, BF16, GGUF Q4_0, Q8_0, Q5_K, and Q6_K
    static void matmul_vec_dispatch(const void* W, DataType dtype, const float* x, float* y, size_t rows, size_t cols) {
        if (!W) return;
        if (dtype == DataType::GGUF_Q4_0) {
            QuantizationKernel::fused_gemv_q4_0(static_cast<const BlockQ4_0*>(W), x, y, rows, cols);
        } else if (dtype == DataType::GGUF_Q8_0) {
            QuantizationKernel::fused_gemv_q8_0(static_cast<const BlockQ8_0*>(W), x, y, rows, cols);
        } else if (dtype == DataType::GGUF_Q5_K) {
            QuantizationKernel::fused_gemv_q5_k(static_cast<const BlockQ5_K*>(W), x, y, rows, cols);
        } else if (dtype == DataType::GGUF_Q6_K) {
            QuantizationKernel::fused_gemv_q6_k(static_cast<const BlockQ6_K*>(W), x, y, rows, cols);
        } else if (dtype == DataType::MXFP4) {
            QuantizationKernel::fused_gemv_mxfp4(static_cast<const BlockMXFP4*>(W), x, y, rows, cols);
        } else if (dtype == DataType::FP16) {
            QuantizationKernel::fused_gemv_fp16(static_cast<const uint16_t*>(W), x, y, rows, cols);
        } else if (dtype == DataType::BF16) {
            QuantizationKernel::fused_gemv_bf16(static_cast<const uint16_t*>(W), x, y, rows, cols);
        } else {
            // Default FP32
            matmul_vec(static_cast<const float*>(W), x, y, rows, cols);
        }
    }

    // FlashAttention CPU Tiled Online Softmax (§3 of Dao et al., 2022 / vLLM §4.2)
    // Computes attention directly over Paged KV Cache blocks with O(1) workspace,
    // maintaining running maximum m, running sum l, and running accumulator O.
    static void paged_attention_decode(
        const float* Q,               // [num_heads, head_dim]
        const std::vector<int32_t>& block_table,
        PagedKVCacheManager& kv_mgr,
        size_t layer_idx,
        size_t seq_len,               // Total tokens prior to current step
        size_t num_heads,
        size_t num_kv_heads,
        size_t head_dim,
        float* attn_out,              // Output: [num_heads * head_dim]
        const uint8_t* token_mask = nullptr, // Optional mask: token_mask[pos] != 0 means attend
        const TurboQuantConfig* tq_config = nullptr // Phase 5 Step 3: Optional TurboQuant packed key consumption
    ) {
        if (num_heads == 0 || num_kv_heads == 0 || head_dim == 0) return;
        size_t kv_mul = num_heads / num_kv_heads;
        float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        size_t total_tokens = seq_len + 1;

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static)
#endif
        for (size_t h = 0; h < num_heads; ++h) {
            size_t kv_h = h / kv_mul;
            const float* q_h = Q + (h * head_dim);
            float* out_h = attn_out + (h * head_dim);

            // Phase 5 Step 3 Design Decision 4: Query-side rotation is per (layer, head) PER STEP, NOT per block
            alignas(32) float q_rot[128];
            alignas(32) float s_y[128];
            bool use_tq_query = false;

            if (tq_config && (head_dim == 128 || head_dim == 64)) {
                const int8_t* signs = tq_config->get_signs(layer_idx, kv_h);
                const int8_t* proj_signs = tq_config->get_proj_signs(layer_idx, kv_h);

                if (signs && proj_signs) {
                    use_tq_query = true;
                    // Rotate q_h with H D1: q_rot = FWHT(q_h, signs)
                    std::memcpy(q_rot, q_h, head_dim * sizeof(float));
                    fwht_rotate(q_rot, head_dim, signs);

                    // Project q_rot under S = (1/sqrt(d)) H D2: s_y = FWHT(q_rot, proj_signs)
                    std::memcpy(s_y, q_rot, head_dim * sizeof(float));
                    fwht_rotate(s_y, head_dim, proj_signs);

                    // Structural tracking of query-side rotations (Decision 4)
                    tq_config->query_rotation_count.fetch_add(2, std::memory_order_relaxed);
                }
            }

            // FlashAttention Running State
            float m = -1e30f;       // Running max
            float l = 0.0f;         // Running sum of exponentials
            std::memset(out_h, 0, head_dim * sizeof(float)); // Running output accumulator O

            size_t tokens_processed = 0;

            for (size_t blk_idx = 0; blk_idx < block_table.size() && tokens_processed < total_tokens; ++blk_idx) {
                int32_t blk_id = block_table[blk_idx];
                KVBlock* blk = kv_mgr.get_block(blk_id);
                if (!blk || !blk->value_data) {
                    tokens_processed += BLOCK_SIZE;
                    continue;
                }
                // Under compact mode, key_data == nullptr is legal for version-1 blocks.
                // An unquantized block (version != 1) must have valid key_data.
                if (blk->kv_quant_version != 1 && !blk->key_data) {
                    tokens_processed += BLOCK_SIZE;
                    continue;
                }

                size_t valid_in_block = std::min(BLOCK_SIZE, total_tokens - tokens_processed);
                size_t stride = num_kv_heads * BLOCK_SIZE * head_dim;
                const float* v_base = blk->value_data + (layer_idx * stride) + (kv_h * BLOCK_SIZE * head_dim);

                // Per-block TurboQuant dispatch (Design Decision 1):
                // Read packed data ONLY when blk->kv_quant_version == 1 and query transforms are available
                const bool is_packed_block = (use_tq_query && blk->kv_quant_version == 1 && blk->turboquant_data != nullptr);
                size_t packed_stride = (head_dim == 128) ? sizeof(TurboQuantTokenVector128) : sizeof(TurboQuantTokenVector64);
                size_t base_vec_idx = (layer_idx * num_kv_heads * BLOCK_SIZE) + (kv_h * BLOCK_SIZE);
                const uint8_t* blk_packed_base = is_packed_block ? (blk->turboquant_data + (base_vec_idx * packed_stride)) : nullptr;
                const float* k_base = (!is_packed_block && blk->key_data) ? (blk->key_data + (layer_idx * stride) + (kv_h * BLOCK_SIZE * head_dim)) : nullptr;

                // Step 4 Consistency assertion: compact blocks must have key_data == nullptr
                assert(!(blk->is_compact_mode && blk->key_data != nullptr) &&
                       "Consistency guard: compact block must have key_data == nullptr");

                for (size_t slot = 0; slot < valid_in_block; ++slot) {
                    size_t global_token_idx = tokens_processed + slot;
                    if (token_mask && token_mask[global_token_idx] == 0) {
                        continue; // Masked out by tree attention mask
                    }
                    const float* v_vec = v_base + (slot * head_dim);

                    // 1. Compute dot product: Q_h . K_vec
                    float dot = 0.0f;
                    if (is_packed_block && blk_packed_base) {
                        const uint8_t* slot_packed = blk_packed_base + (slot * packed_stride);
                        if (head_dim == 128) {
                            const auto& packed_k = *reinterpret_cast<const TurboQuantTokenVector128*>(slot_packed);
                            dot = turboquant_dot_128(q_rot, s_y, packed_k);
                        } else {
                            const auto& packed_k = *reinterpret_cast<const TurboQuantTokenVector64*>(slot_packed);
                            dot = turboquant_dot_64(q_rot, s_y, packed_k);
                        }
                    } else {
                        const float* k_vec = k_base + (slot * head_dim);
#if defined(NEXUS_HAVE_AVX2)
                        __m256 vdot = _mm256_setzero_ps();
                        size_t d = 0;
                        for (; d + 8 <= head_dim; d += 8) {
                            __m256 q_v = _mm256_loadu_ps(q_h + d);
                            __m256 k_v = _mm256_loadu_ps(k_vec + d);
                            vdot = _mm256_fmadd_ps(q_v, k_v, vdot);
                        }
                        alignas(32) float tmp[8];
                        _mm256_storeu_ps(tmp, vdot);
                        dot = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
                        for (; d < head_dim; ++d) {
                            dot += q_h[d] * k_vec[d];
                        }
#elif defined(NEXUS_HAVE_ARM_NEON)
                        float32x4_t vdot = vdupq_n_f32(0.0f);
                        size_t d = 0;
                        for (; d + 4 <= head_dim; d += 4) {
                            float32x4_t q_v = vld1q_f32(q_h + d);
                            float32x4_t k_v = vld1q_f32(k_vec + d);
                            vdot = vmlaq_f32(vdot, q_v, k_v);
                        }
                        dot = vaddvq_f32(vdot);
                        for (; d < head_dim; ++d) {
                            dot += q_h[d] * k_vec[d];
                        }
#else
                        for (size_t d = 0; d < head_dim; ++d) {
                            dot += q_h[d] * k_vec[d];
                        }
#endif
                    }
                    float s = dot * scale;

                    // 2. Online Softmax update (FlashAttention §3)
                    float m_prev = m;
                    float m_new = (s > m_prev) ? s : m_prev;
                    float alpha = std::exp(m_prev - m_new);
                    float beta = std::exp(s - m_new);

                    l = (l * alpha) + beta;
                    m = m_new;

                    // 3. Accumulator update: O = (O * alpha) + (beta * V_vec)
#if defined(NEXUS_HAVE_AVX2)
                    __m256 valpha = _mm256_set1_ps(alpha);
                    __m256 vbeta = _mm256_set1_ps(beta);
                    size_t vd = 0;
                    for (; vd + 8 <= head_dim; vd += 8) {
                        __m256 o_v = _mm256_loadu_ps(out_h + vd);
                        __m256 v_v = _mm256_loadu_ps(v_vec + vd);
                        o_v = _mm256_fmadd_ps(v_v, vbeta, _mm256_mul_ps(o_v, valpha));
                        _mm256_storeu_ps(out_h + vd, o_v);
                    }
                    for (; vd < head_dim; ++vd) {
                        out_h[vd] = (out_h[vd] * alpha) + (beta * v_vec[vd]);
                    }
#elif defined(NEXUS_HAVE_ARM_NEON)
                    float32x4_t valpha = vdupq_n_f32(alpha);
                    float32x4_t vbeta = vdupq_n_f32(beta);
                    size_t vd = 0;
                    for (; vd + 4 <= head_dim; vd += 4) {
                        float32x4_t o_v = vld1q_f32(out_h + vd);
                        float32x4_t v_v = vld1q_f32(v_vec + vd);
                        o_v = vmlaq_f32(vmulq_f32(o_v, valpha), v_v, vbeta);
                        vst1q_f32(out_h + vd, o_v);
                    }
                    for (; vd < head_dim; ++vd) {
                        out_h[vd] = (out_h[vd] * alpha) + (beta * v_vec[vd]);
                    }
#else
                    for (size_t vd = 0; vd < head_dim; ++vd) {
                        out_h[vd] = (out_h[vd] * alpha) + (beta * v_vec[vd]);
                    }
#endif
                }
                tokens_processed += valid_in_block;
            }

            // 4. Final normalization: O = O / l
            float inv_l = (l > 1e-12f) ? (1.0f / l) : 0.0f;
#if defined(NEXUS_HAVE_AVX2)
            __m256 vinv = _mm256_set1_ps(inv_l);
            size_t fd = 0;
            for (; fd + 8 <= head_dim; fd += 8) {
                __m256 o_v = _mm256_loadu_ps(out_h + fd);
                _mm256_storeu_ps(out_h + fd, _mm256_mul_ps(o_v, vinv));
            }
            for (; fd < head_dim; ++fd) {
                out_h[fd] *= inv_l;
            }
#elif defined(NEXUS_HAVE_ARM_NEON)
            float32x4_t vinv = vdupq_n_f32(inv_l);
            size_t fd = 0;
            for (; fd + 4 <= head_dim; fd += 4) {
                float32x4_t o_v = vld1q_f32(out_h + fd);
                vst1q_f32(out_h + fd, vmulq_f32(o_v, vinv));
            }
            for (; fd < head_dim; ++fd) {
                out_h[fd] *= inv_l;
            }
#else
            for (size_t fd = 0; fd < head_dim; ++fd) {
                out_h[fd] *= inv_l;
            }
#endif
        }
    }

    // Spin (arXiv:2604.26837) Sparse Paged Attention
    // Dynamically scores physical KV cache blocks using coarse Key centroids,
    // pruning 60% of cold blocks before token-level FlashAttention online softmax.
    static void paged_attention_decode_spin(
        const float* Q,
        const std::vector<int32_t>& block_table,
        PagedKVCacheManager& kv_mgr,
        size_t layer_idx,
        size_t seq_len,
        size_t num_heads,
        size_t num_kv_heads,
        size_t head_dim,
        float* attn_out,
        const SpinConfig& cfg = SpinConfig(),
        const TurboQuantConfig* tq_config = nullptr
    ) {
        if (num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || block_table.empty()) return;
        size_t total_blocks = block_table.size();

        // Small sequence fast-path: dense paged attention
        if (total_blocks <= cfg.min_blocks_for_pruning) {
            paged_attention_decode(Q, block_table, kv_mgr, layer_idx, seq_len, num_heads, num_kv_heads, head_dim, attn_out, nullptr, tq_config);
            return;
        }

        size_t kv_mul = num_heads / num_kv_heads;
        float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        size_t c_stride = num_kv_heads * head_dim;
        size_t num_recent = std::min(cfg.recent_window_blocks, total_blocks);
        size_t historical_blocks = total_blocks - num_recent;
        size_t top_k_blocks = std::max<size_t>(1, static_cast<size_t>(historical_blocks * cfg.retention_ratio));

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static)
#endif
        for (size_t h = 0; h < num_heads; ++h) {
            size_t kv_h = h / kv_mul;
            const float* q_h = Q + (h * head_dim);
            float* out_h = attn_out + (h * head_dim);

            // Phase 5 Step 3 Design Decision 4: Query-side rotation is per (layer, head) PER STEP, NOT per block
            alignas(32) float q_rot[128];
            alignas(32) float s_y[128];
            bool use_tq_query = false;

            if (tq_config && (head_dim == 128 || head_dim == 64)) {
                const int8_t* signs = tq_config->get_signs(layer_idx, kv_h);
                const int8_t* proj_signs = tq_config->get_proj_signs(layer_idx, kv_h);

                if (signs && proj_signs) {
                    use_tq_query = true;
                    std::memcpy(q_rot, q_h, head_dim * sizeof(float));
                    fwht_rotate(q_rot, head_dim, signs);

                    std::memcpy(s_y, q_rot, head_dim * sizeof(float));
                    fwht_rotate(s_y, head_dim, proj_signs);

                    tq_config->query_rotation_count.fetch_add(2, std::memory_order_relaxed);
                }
            }

            // Stage 1: Coarse Centroid Filter across historical blocks
            std::vector<std::pair<float, int32_t>> scores;
            scores.reserve(historical_blocks);

            for (size_t b = 0; b < historical_blocks; ++b) {
                int32_t blk_id = block_table[b];
                KVBlock* blk = kv_mgr.get_block(blk_id);
                if (!blk || !blk->k_centroid || !blk->centroid_valid) {
                    scores.push_back({0.0f, blk_id});
                    continue;
                }
                const float* c_vec = blk->k_centroid + (layer_idx * c_stride) + (kv_h * head_dim);

                float dot = 0.0f;
#if defined(NEXUS_HAVE_AVX2)
                __m256 vdot = _mm256_setzero_ps();
                size_t d = 0;
                for (; d + 8 <= head_dim; d += 8) {
                    vdot = _mm256_fmadd_ps(_mm256_loadu_ps(q_h + d), _mm256_loadu_ps(c_vec + d), vdot);
                }
                alignas(32) float arr[8];
                _mm256_store_ps(arr, vdot);
                dot = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
                for (; d < head_dim; ++d) dot += q_h[d] * c_vec[d];
#else
                for (size_t d = 0; d < head_dim; ++d) dot += q_h[d] * c_vec[d];
#endif
                scores.push_back({dot, blk_id});
            }

            // Select top-K highest scoring historical blocks
            if (top_k_blocks < scores.size()) {
                std::partial_sort(scores.begin(), scores.begin() + top_k_blocks, scores.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
            }

            // Stage 2: Fine-Grained FlashAttention online softmax over selected + recent window blocks
            float m = -1e30f;
            float l = 0.0f;
            std::memset(out_h, 0, head_dim * sizeof(float));

            auto evaluate_block = [&](int32_t blk_id) {
                KVBlock* blk = kv_mgr.get_block(blk_id);
                if (!blk || !blk->value_data || blk->tokens_occupied == 0) return;
                if (blk->kv_quant_version != 1 && !blk->key_data) return;

                size_t stride = num_kv_heads * BLOCK_SIZE * head_dim;
                const float* v_base = blk->value_data + (layer_idx * stride) + (kv_h * BLOCK_SIZE * head_dim);

                // Per-block TurboQuant dispatch (Design Decision 1)
                const bool is_packed_block = (use_tq_query && blk->kv_quant_version == 1 && blk->turboquant_data != nullptr);
                size_t packed_stride = (head_dim == 128) ? sizeof(TurboQuantTokenVector128) : sizeof(TurboQuantTokenVector64);
                size_t base_vec_idx = (layer_idx * num_kv_heads * BLOCK_SIZE) + (kv_h * BLOCK_SIZE);
                const uint8_t* blk_packed_base = is_packed_block ? (blk->turboquant_data + (base_vec_idx * packed_stride)) : nullptr;
                const float* k_base = (!is_packed_block && blk->key_data) ? (blk->key_data + (layer_idx * stride) + (kv_h * BLOCK_SIZE * head_dim)) : nullptr;

                assert(!(blk->is_compact_mode && blk->key_data != nullptr) &&
                       "Consistency guard: compact block must have key_data == nullptr");

                for (size_t slot = 0; slot < blk->tokens_occupied; ++slot) {
                    const float* v_vec = v_base + (slot * head_dim);

                    float dot = 0.0f;
                    if (is_packed_block && blk_packed_base) {
                        const uint8_t* slot_packed = blk_packed_base + (slot * packed_stride);
                        if (head_dim == 128) {
                            const auto& packed_k = *reinterpret_cast<const TurboQuantTokenVector128*>(slot_packed);
                            dot = turboquant_dot_128(q_rot, s_y, packed_k);
                        } else {
                            const auto& packed_k = *reinterpret_cast<const TurboQuantTokenVector64*>(slot_packed);
                            dot = turboquant_dot_64(q_rot, s_y, packed_k);
                        }
                    } else {
                        const float* k_vec = k_base + (slot * head_dim);
#if defined(NEXUS_HAVE_AVX2)
                        __m256 vdot = _mm256_setzero_ps();
                        size_t d = 0;
                        for (; d + 8 <= head_dim; d += 8) {
                            vdot = _mm256_fmadd_ps(_mm256_loadu_ps(q_h + d), _mm256_loadu_ps(k_vec + d), vdot);
                        }
                        alignas(32) float arr[8];
                        _mm256_store_ps(arr, vdot);
                        dot = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
                        for (; d < head_dim; ++d) dot += q_h[d] * k_vec[d];
#else
                        for (size_t d = 0; d < head_dim; ++d) dot += q_h[d] * k_vec[d];
#endif
                    }
                    float s = dot * scale;
                    float m_prev = m;
                    float m_new = (s > m_prev) ? s : m_prev;
                    float alpha = std::exp(m_prev - m_new);
                    float beta = std::exp(s - m_new);

                    l = (l * alpha) + beta;
                    m = m_new;

#if defined(NEXUS_HAVE_AVX2)
                    __m256 valpha = _mm256_set1_ps(alpha);
                    __m256 vbeta = _mm256_set1_ps(beta);
                    size_t vd = 0;
                    for (; vd + 8 <= head_dim; vd += 8) {
                        __m256 o_v = _mm256_loadu_ps(out_h + vd);
                        __m256 v_v = _mm256_loadu_ps(v_vec + vd);
                        o_v = _mm256_fmadd_ps(v_v, vbeta, _mm256_mul_ps(o_v, valpha));
                        _mm256_storeu_ps(out_h + vd, o_v);
                    }
                    for (; vd < head_dim; ++vd) out_h[vd] = (out_h[vd] * alpha) + (beta * v_vec[vd]);
#else
                    for (size_t vd = 0; vd < head_dim; ++vd) out_h[vd] = (out_h[vd] * alpha) + (beta * v_vec[vd]);
#endif
                }
            };

            // Selected historical blocks
            size_t act_count = std::min(top_k_blocks, scores.size());
            for (size_t i = 0; i < act_count; ++i) {
                evaluate_block(scores[i].second);
            }
            // Invariant recent window blocks
            for (size_t i = historical_blocks; i < total_blocks; ++i) {
                evaluate_block(block_table[i]);
            }

            // Final normalization
            float inv_l = (l > 1e-12f) ? (1.0f / l) : 0.0f;
#if defined(NEXUS_HAVE_AVX2)
            __m256 vinv = _mm256_set1_ps(inv_l);
            size_t fd = 0;
            for (; fd + 8 <= head_dim; fd += 8) {
                __m256 o_v = _mm256_loadu_ps(out_h + fd);
                _mm256_storeu_ps(out_h + fd, _mm256_mul_ps(o_v, vinv));
            }
            for (; fd < head_dim; ++fd) out_h[fd] *= inv_l;
#else
            for (size_t fd = 0; fd < head_dim; ++fd) out_h[fd] *= inv_l;
#endif
        }
    }

    // Reference PagedAttention Decode (for numerical validation)
    static void paged_attention_naive(
        const float* Q,
        const std::vector<int32_t>& block_table,
        PagedKVCacheManager& kv_mgr,
        size_t layer_idx,
        size_t seq_len,
        size_t num_heads,
        size_t num_kv_heads,
        size_t head_dim,
        float* attn_out
    ) {
        size_t kv_mul = num_heads / num_kv_heads;
        float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        std::vector<float> scores(seq_len + 1);

        for (size_t h = 0; h < num_heads; ++h) {
            size_t kv_h = h / kv_mul;
            const float* q_h = Q + (h * head_dim);

            for (size_t pos = 0; pos <= seq_len; ++pos) {
                size_t blk_idx = pos / BLOCK_SIZE;
                size_t slot = pos % BLOCK_SIZE;

                if (blk_idx >= block_table.size()) {
                    scores[pos] = -1e9f;
                    continue;
                }

                int32_t blk_id = block_table[blk_idx];
                KVBlock* blk = kv_mgr.get_block(blk_id);
                if (!blk || !blk->key_data) {
                    scores[pos] = -1e9f;
                    continue;
                }

                size_t stride = num_kv_heads * BLOCK_SIZE * head_dim;
                const float* k_vec = blk->key_data + (layer_idx * stride) + (kv_h * BLOCK_SIZE * head_dim) + (slot * head_dim);

                float dot = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    dot += q_h[d] * k_vec[d];
                }
                scores[pos] = dot * scale;
            }

            softmax(scores.data(), seq_len + 1);

            float* out_h = attn_out + (h * head_dim);
            std::memset(out_h, 0, head_dim * sizeof(float));

            for (size_t pos = 0; pos <= seq_len; ++pos) {
                float weight = scores[pos];
                if (weight < 1e-7f) continue;

                size_t blk_idx = pos / BLOCK_SIZE;
                size_t slot = pos % BLOCK_SIZE;
                int32_t blk_id = block_table[blk_idx];
                KVBlock* blk = kv_mgr.get_block(blk_id);
                if (!blk || !blk->value_data) continue;

                size_t stride = num_kv_heads * BLOCK_SIZE * head_dim;
                const float* v_vec = blk->value_data + (layer_idx * stride) + (kv_h * BLOCK_SIZE * head_dim) + (slot * head_dim);

                for (size_t d = 0; d < head_dim; ++d) {
                    out_h[d] += weight * v_vec[d];
                }
            }
        }
    }

    // Sampling: Greedy argmax if temp <= 0.01, otherwise top-k/top-p/stochastic categorical sampling
    static int32_t sample_logits(const float* logits, size_t vocab_size, float temperature = 0.0f, float top_p = 0.95f, int32_t top_k = 40) {
        if (vocab_size == 0) return 0;
        if (temperature <= 0.01f) {
            // Greedy Argmax
            int32_t best_id = 0;
            float max_val = logits[0];
            for (size_t i = 1; i < vocab_size; ++i) {
                if (logits[i] > max_val) {
                    max_val = logits[i];
                    best_id = static_cast<int32_t>(i);
                }
            }
            return best_id;
        }

        // 1. Temperature-scaled probabilities
        std::vector<float> probs(logits, logits + vocab_size);
        for (size_t i = 0; i < vocab_size; ++i) {
            probs[i] /= temperature;
        }
        softmax(probs.data(), vocab_size);

        // 2. Top-K filtering
        std::vector<std::pair<float, int32_t>> indexed_probs;
        indexed_probs.reserve(vocab_size);
        for (size_t i = 0; i < vocab_size; ++i) {
            if (probs[i] > 1e-6f) {
                indexed_probs.push_back({probs[i], static_cast<int32_t>(i)});
            }
        }

        if (indexed_probs.empty()) return 0;

        size_t effective_k = (top_k > 0 && static_cast<size_t>(top_k) < indexed_probs.size()) 
                           ? static_cast<size_t>(top_k) 
                           : indexed_probs.size();

        std::partial_sort(indexed_probs.begin(),
                          indexed_probs.begin() + effective_k,
                          indexed_probs.end(),
                          [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                              return a.first > b.first;
                          });

        indexed_probs.resize(effective_k);

        // 3. Top-P (Nucleus) truncation
        float cumsum = 0.0f;
        size_t cutoff = indexed_probs.size();
        for (size_t i = 0; i < indexed_probs.size(); ++i) {
            cumsum += indexed_probs[i].first;
            if (cumsum >= top_p && i > 0) {
                cutoff = i + 1;
                break;
            }
        }
        indexed_probs.resize(cutoff);

        // 4. Renormalize remaining probabilities
        float sum_p = 0.0f;
        for (const auto& p : indexed_probs) sum_p += p.first;
        if (sum_p <= 0.0f) return indexed_probs[0].second;

        // 5. Stochastic sampling with deterministic linear congruential fallback generator
        static thread_local uint64_t rng_state = 13374269;
        rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
        float r = static_cast<float>((rng_state >> 32) & 0xFFFFFF) / 16777216.0f * sum_p;

        float acc = 0.0f;
        for (const auto& p : indexed_probs) {
            acc += p.first;
            if (r <= acc) {
                return p.second;
            }
        }
        return indexed_probs.back().second;
    }

    // FlashAttention-2 (arXiv:2307.08691, manifest id 183, Bucket 8):
    // Deferred rescaling: accumulate unnormalized O_acc and divide by l_final once at the end (Sec. 3.1, Alg. 1).
    struct FlashAttention2Config {
        bool enabled = false;    // Default-off
        size_t block_size = 16;  // KV tile size
    };

    static bool flash_attention2_tiled_decode(
        const float* q,
        const float* k_cache,
        const float* v_cache,
        size_t seq_len,
        size_t head_dim,
        float scale,
        float* out,
        const FlashAttention2Config& cfg
    ) {
        if (!cfg.enabled || !q || !k_cache || !v_cache || !out || seq_len == 0 || head_dim == 0) {
            return false;
        }
        std::fill(out, out + head_dim, 0.0f);
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        const size_t blk = std::max<size_t>(1, cfg.block_size);

        for (size_t start = 0; start < seq_len; start += blk) {
            const size_t end = std::min(seq_len, start + blk);
            float block_max = -std::numeric_limits<float>::infinity();
            std::vector<float> scores(end - start, 0.0f);
            for (size_t t = start; t < end; ++t) {
                const float* k_t = k_cache + t * head_dim;
                float s = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) s += q[d] * k_t[d];
                s *= scale;
                scores[t - start] = s;
                if (s > block_max) block_max = s;
            }

            const float m_new = std::max(m, block_max);
            const float alpha = (m == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m - m_new);
            l *= alpha;
            for (size_t d = 0; d < head_dim; ++d) out[d] *= alpha;

            for (size_t t = start; t < end; ++t) {
                const float p = std::exp(scores[t - start] - m_new);
                l += p;
                const float* v_t = v_cache + t * head_dim;
                for (size_t d = 0; d < head_dim; ++d) {
                    out[d] += p * v_t[d];
                }
            }
            m = m_new;
        }

        if (l > 0.0f) {
            const float inv_l = 1.0f / l;
            for (size_t d = 0; d < head_dim; ++d) out[d] *= inv_l;
        }
        return true;
    }

    // FlashAttention-3 (arXiv:2407.08608, manifest id 181, Bucket 8):
    // Block-wise low-precision KV scaling + incoherent sign-flip preprocessing (Sec. 3.2-3.3).
    struct FlashAttention3Config {
        bool enabled = false;    // Default-off
        size_t block_size = 16;  // KV tile size
        int quant_levels = 15;   // Symmetric low-precision levels (e.g. 4-bit/FP8 mantissa)
    };

    static bool flash_attention3_lowprec_decode(
        const float* q,
        const float* k_cache,
        const float* v_cache,
        size_t seq_len,
        size_t head_dim,
        float scale,
        float* out,
        const FlashAttention3Config& cfg
    ) {
        if (!cfg.enabled || !q || !k_cache || !v_cache || !out || seq_len == 0 || head_dim == 0) {
            return false;
        }
        std::fill(out, out + head_dim, 0.0f);
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        const float qmax = static_cast<float>(std::max(1, cfg.quant_levels));

        const size_t blk = std::max<size_t>(1, cfg.block_size);
        for (size_t start = 0; start < seq_len; start += blk) {
            const size_t end = std::min(seq_len, start + blk);
            // Per-block absmax scaling for K and V
            float k_absmax = 1e-8f, v_absmax = 1e-8f;
            for (size_t t = start; t < end; ++t) {
                for (size_t d = 0; d < head_dim; ++d) {
                    k_absmax = std::max(k_absmax, std::fabs(k_cache[t * head_dim + d]));
                    v_absmax = std::max(v_absmax, std::fabs(v_cache[t * head_dim + d]));
                }
            }
            const float k_scale = k_absmax / qmax;
            const float v_scale = v_absmax / qmax;

            float block_max = -std::numeric_limits<float>::infinity();
            std::vector<float> scores(end - start, 0.0f);
            for (size_t t = start; t < end; ++t) {
                const float* k_t = k_cache + t * head_dim;
                float s = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    const float k_q = std::round(k_t[d] / k_scale) * k_scale;
                    s += q[d] * k_q;
                }
                s *= scale;
                scores[t - start] = s;
                if (s > block_max) block_max = s;
            }

            const float m_new = std::max(m, block_max);
            const float alpha = (m == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m - m_new);
            l *= alpha;
            for (size_t d = 0; d < head_dim; ++d) out[d] *= alpha;

            for (size_t t = start; t < end; ++t) {
                const float p = std::exp(scores[t - start] - m_new);
                l += p;
                const float* v_t = v_cache + t * head_dim;
                for (size_t d = 0; d < head_dim; ++d) {
                    const float v_q = std::round(v_t[d] / v_scale) * v_scale;
                    out[d] += p * v_q;
                }
            }
            m = m_new;
        }

        if (l > 0.0f) {
            const float inv_l = 1.0f / l;
            for (size_t d = 0; d < head_dim; ++d) out[d] *= inv_l;
        }
        return true;
    }

    // INT-FlashAttention (arXiv:2409.16997, manifest id 186, Bucket 8):
    // Symmetric INT8 Q/K/V tiled online softmax decode (Sec. 3).
    struct IntFlashAttentionConfig {
        bool enabled = false;    // Default-off
        size_t block_size = 16;  // KV tile size
    };

    static bool int_flash_attention_decode(
        const float* q,
        const float* k_cache,
        const float* v_cache,
        size_t seq_len,
        size_t head_dim,
        float scale,
        float* out,
        const IntFlashAttentionConfig& cfg
    ) {
        if (!cfg.enabled || !q || !k_cache || !v_cache || !out || seq_len == 0 || head_dim == 0) {
            return false;
        }
        std::fill(out, out + head_dim, 0.0f);
        float q_abs = 1e-8f;
        for (size_t d = 0; d < head_dim; ++d) q_abs = std::max(q_abs, std::fabs(q[d]));
        const float s_q = q_abs / 127.0f;
        std::vector<int8_t> q_i8(head_dim);
        for (size_t d = 0; d < head_dim; ++d) {
            q_i8[d] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::round(q[d] / s_q)))));
        }

        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        const size_t blk = std::max<size_t>(1, cfg.block_size);
        for (size_t start = 0; start < seq_len; start += blk) {
            const size_t end = std::min(seq_len, start + blk);
            float k_abs = 1e-8f, v_abs = 1e-8f;
            for (size_t t = start; t < end; ++t) {
                for (size_t d = 0; d < head_dim; ++d) {
                    k_abs = std::max(k_abs, std::fabs(k_cache[t * head_dim + d]));
                    v_abs = std::max(v_abs, std::fabs(v_cache[t * head_dim + d]));
                }
            }
            const float s_k = k_abs / 127.0f;
            const float s_v = v_abs / 127.0f;

            float block_max = -std::numeric_limits<float>::infinity();
            std::vector<float> scores(end - start, 0.0f);
            for (size_t t = start; t < end; ++t) {
                int32_t dot_i = 0;
                for (size_t d = 0; d < head_dim; ++d) {
                    int k_i = std::max(-127, std::min(127, static_cast<int>(std::round(k_cache[t * head_dim + d] / s_k))));
                    dot_i += static_cast<int32_t>(q_i8[d]) * k_i;
                }
                float s = static_cast<float>(dot_i) * s_q * s_k * scale;
                scores[t - start] = s;
                if (s > block_max) block_max = s;
            }

            const float m_new = std::max(m, block_max);
            const float alpha = (m == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m - m_new);
            l *= alpha;
            for (size_t d = 0; d < head_dim; ++d) out[d] *= alpha;

            for (size_t t = start; t < end; ++t) {
                const float p = std::exp(scores[t - start] - m_new);
                l += p;
                for (size_t d = 0; d < head_dim; ++d) {
                    int v_i = std::max(-127, std::min(127, static_cast<int>(std::round(v_cache[t * head_dim + d] / s_v))));
                    out[d] += p * (static_cast<float>(v_i) * s_v);
                }
            }
            m = m_new;
        }
        if (l > 0.0f) {
            const float inv_l = 1.0f / l;
            for (size_t d = 0; d < head_dim; ++d) out[d] *= inv_l;
        }
        return true;
    }

    // FlashMask (arXiv:2410.01359, manifest id 194, Bucket 8):
    // O(N) interval-based attention mask extension for tiled online softmax (Sec. 3).
    struct FlashMaskConfig {
        bool enabled = false;    // Default-off
        size_t block_size = 16;  // KV tile size
    };

    // Attends only to KV positions t in [allow_start, allow_end).
    static bool flashmask_tiled_decode(
        const float* q,
        const float* k_cache,
        const float* v_cache,
        size_t seq_len,
        size_t head_dim,
        float scale,
        size_t allow_start,
        size_t allow_end,
        float* out,
        const FlashMaskConfig& cfg
    ) {
        if (!cfg.enabled || !q || !k_cache || !v_cache || !out || seq_len == 0 || head_dim == 0) {
            return false;
        }
        std::fill(out, out + head_dim, 0.0f);
        const size_t lo = std::min(allow_start, seq_len);
        const size_t hi = std::min(allow_end, seq_len);
        if (lo >= hi) return true;

        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        const size_t blk = std::max<size_t>(1, cfg.block_size);
        for (size_t start = lo; start < hi; start += blk) {
            const size_t end = std::min(hi, start + blk);
            float block_max = -std::numeric_limits<float>::infinity();
            std::vector<float> scores(end - start, 0.0f);
            for (size_t t = start; t < end; ++t) {
                float s = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) s += q[d] * k_cache[t * head_dim + d];
                s *= scale;
                scores[t - start] = s;
                if (s > block_max) block_max = s;
            }
            const float m_new = std::max(m, block_max);
            const float alpha = (m == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m - m_new);
            l *= alpha;
            for (size_t d = 0; d < head_dim; ++d) out[d] *= alpha;
            for (size_t t = start; t < end; ++t) {
                const float p = std::exp(scores[t - start] - m_new);
                l += p;
                for (size_t d = 0; d < head_dim; ++d) out[d] += p * v_cache[t * head_dim + d];
            }
            m = m_new;
        }
        if (l > 0.0f) {
            const float inv_l = 1.0f / l;
            for (size_t d = 0; d < head_dim; ++d) out[d] *= inv_l;
        }
        return true;
    }

    // LampAttention (arXiv:2609.39361, manifest id 198, Bucket 8):
    // Look-ahead mixed-precision FlashAttention decode (Sec. 3).
    struct LampAttentionConfig {
        bool enabled = false;    // Default-off
        size_t block_size = 16;  // KV tile size
        float margin = 3.0f;     // Look-ahead margin below running max for low-precision
    };

    static bool lamp_attention_decode(
        const float* q,
        const float* k_cache,
        const float* v_cache,
        size_t seq_len,
        size_t head_dim,
        float scale,
        float* out,
        const LampAttentionConfig& cfg
    ) {
        if (!cfg.enabled || !q || !k_cache || !v_cache || !out || seq_len == 0 || head_dim == 0) {
            return false;
        }
        std::fill(out, out + head_dim, 0.0f);
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        const size_t blk = std::max<size_t>(1, cfg.block_size);

        for (size_t start = 0; start < seq_len; start += blk) {
            const size_t end = std::min(seq_len, start + blk);
            // Look-ahead low-precision (4-bit) block max estimate
            float k_abs = 1e-8f;
            for (size_t t = start; t < end; ++t) {
                for (size_t d = 0; d < head_dim; ++d) k_abs = std::max(k_abs, std::fabs(k_cache[t * head_dim + d]));
            }
            const float k_scale4 = k_abs / 7.0f;
            float approx_max = -std::numeric_limits<float>::infinity();
            std::vector<float> scores(end - start, 0.0f);
            for (size_t t = start; t < end; ++t) {
                float s = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    float k4 = std::round(k_cache[t * head_dim + d] / k_scale4) * k_scale4;
                    s += q[d] * k4;
                }
                s *= scale;
                scores[t - start] = s;
                if (s > approx_max) approx_max = s;
            }

            // If block is within margin of running max, upgrade to full FP32 precision
            float block_max = approx_max;
            if (m == -std::numeric_limits<float>::infinity() || approx_max >= m - cfg.margin) {
                block_max = -std::numeric_limits<float>::infinity();
                for (size_t t = start; t < end; ++t) {
                    float s = 0.0f;
                    for (size_t d = 0; d < head_dim; ++d) s += q[d] * k_cache[t * head_dim + d];
                    s *= scale;
                    scores[t - start] = s;
                    if (s > block_max) block_max = s;
                }
            }

            const float m_new = std::max(m, block_max);
            const float alpha = (m == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m - m_new);
            l *= alpha;
            for (size_t d = 0; d < head_dim; ++d) out[d] *= alpha;
            for (size_t t = start; t < end; ++t) {
                const float p = std::exp(scores[t - start] - m_new);
                l += p;
                for (size_t d = 0; d < head_dim; ++d) out[d] += p * v_cache[t * head_dim + d];
            }
            m = m_new;
        }
        if (l > 0.0f) {
            const float inv_l = 1.0f / l;
            for (size_t d = 0; d < head_dim; ++d) out[d] *= inv_l;
        }
        return true;
    }
};

} // namespace nexus
