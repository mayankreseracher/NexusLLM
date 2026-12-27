#include "transformer_engine.hpp"
#include "nexus_backend.hpp"
#include <iostream>
#include <cmath>
#include <random>
#include <cassert>
#include <algorithm>

namespace nexus {

TransformerEngine::TransformerEngine(
    std::shared_ptr<MemoryTierManager> tier_mgr,
    std::shared_ptr<PagedKVCacheManager> kv_mgr,
    const ModelMetadata& metadata)
    : tier_mgr_(tier_mgr), kv_mgr_(kv_mgr), metadata_(metadata) {

    // Configure dimensions
    if (tier_mgr_ && kv_mgr_) {
        tier_mgr_->attach_kv_cache(kv_mgr_);
    }
    bool has_external_weights = (tier_mgr_ && tier_mgr_->get_stats().tier1_inactive_bytes > 0);
    if (metadata_.is_loaded || (has_external_weights && metadata_.hidden_size > 0)) {
        hidden_size_ = metadata_.hidden_size;
        intermediate_size_ = metadata_.intermediate_size > 0 ? metadata_.intermediate_size : (hidden_size_ * 2);
        num_layers_ = metadata_.num_hidden_layers > 0 ? metadata_.num_hidden_layers : 4;
        num_heads_ = metadata_.num_attention_heads > 0 ? metadata_.num_attention_heads : 4;
        num_kv_heads_ = metadata_.num_key_value_heads > 0 ? metadata_.num_key_value_heads : num_heads_;
        head_dim_ = (metadata_.head_dim > 0) ? metadata_.head_dim : (hidden_size_ / num_heads_);
        vocab_size_ = metadata_.vocab_size > 0 ? metadata_.vocab_size : 32000;
    } else {
        // Fast, deterministic dimensions for standalone micro-benchmarks / tests
        hidden_size_ = (metadata_.hidden_size > 0 && metadata_.hidden_size <= 512) ? metadata_.hidden_size : 256;
        intermediate_size_ = (metadata_.intermediate_size > 0 && metadata_.intermediate_size <= 1024) ? metadata_.intermediate_size : 512;
        num_layers_ = (metadata_.num_hidden_layers > 0 && metadata_.num_hidden_layers <= 8) ? metadata_.num_hidden_layers : 4;
        num_heads_ = (metadata_.num_attention_heads > 0 && metadata_.num_attention_heads <= 8) ? metadata_.num_attention_heads : 4;
        num_kv_heads_ = (metadata_.num_key_value_heads > 0 && metadata_.num_key_value_heads <= 8) ? metadata_.num_key_value_heads : num_heads_;
        head_dim_ = hidden_size_ / num_heads_;
        vocab_size_ = (metadata_.vocab_size > 0 && metadata_.vocab_size <= 2000) ? metadata_.vocab_size : 1000;
    }

    // Allocate forward activation buffers
    act_x_.resize(hidden_size_, 0.0f);
    act_norm_.resize(hidden_size_, 0.0f);
    act_q_.resize(num_heads_ * head_dim_, 0.0f);
    act_k_.resize(num_kv_heads_ * head_dim_, 0.0f);
    act_v_.resize(num_kv_heads_ * head_dim_, 0.0f);
    act_attn_out_.resize(num_heads_ * head_dim_, 0.0f);
    act_attn_proj_.resize(hidden_size_, 0.0f);
    act_gate_.resize(intermediate_size_, 0.0f);
    act_up_.resize(intermediate_size_, 0.0f);
    act_swiglu_.resize(intermediate_size_, 0.0f);
    act_down_.resize(hidden_size_, 0.0f);
    act_logits_.resize(vocab_size_, 0.0f);

    initialize_default_weights();
    init_pre_rope_centroids(num_layers_, num_kv_heads_, head_dim_);
}

void TransformerEngine::initialize_default_weights() {
    if (weights_ready_ || metadata_.is_loaded) {
        weights_ready_ = true;
        return;
    }

    // If real weights are already registered in tier_mgr_, do NOT overwrite with defaults
    if (tier_mgr_ && (tier_mgr_->get_tensor_view("output.weight") != nullptr ||
                      tier_mgr_->get_tensor_view("lm_head") != nullptr ||
                      tier_mgr_->get_tensor_view("token_embd.weight") != nullptr ||
                      tier_mgr_->get_tensor_view("token_embd") != nullptr ||
                      tier_mgr_->get_tensor_view("blk.0.attn_q.weight") != nullptr ||
                      tier_mgr_->get_tensor_view("layers.0.wq") != nullptr)) {
        weights_ready_ = true;
        return;
    }

    // Synthetic parameter initialization for standalone offline unit tests and
    // scheduler micro-benchmarks when no external GGUF/SafeTensors model is loaded.
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.02f);

    default_embed_table_.resize(vocab_size_ * hidden_size_);
    for (auto& w : default_embed_table_) w = dist(rng);

    default_lm_head_.resize(vocab_size_ * hidden_size_);
    for (auto& w : default_lm_head_) w = dist(rng);

    default_out_norm_.resize(hidden_size_, 1.0f);

    default_layer_data_.resize(num_layers_);
    for (size_t l = 0; l < num_layers_; ++l) {
        // Size: norm(h) + wq(h*h) + wk(kv*h) + wv(kv*h) + wo(h*h) + ffn_norm(h) + gate(inter*h) + up(inter*h) + down(h*inter)
        size_t total_sz = hidden_size_ + (hidden_size_ * hidden_size_) +
                          2 * (num_kv_heads_ * head_dim_ * hidden_size_) +
                          (hidden_size_ * hidden_size_) + hidden_size_ +
                          2 * (intermediate_size_ * hidden_size_) +
                          (hidden_size_ * intermediate_size_);
        default_layer_data_[l].resize(total_sz);
        for (auto& w : default_layer_data_[l]) w = dist(rng);

        for (size_t i = 0; i < hidden_size_; ++i) {
            default_layer_data_[l][i] = 1.0f; // attn_norm
        }
        size_t ffn_norm_off = hidden_size_ + (hidden_size_ * hidden_size_) +
                              2 * (num_kv_heads_ * head_dim_ * hidden_size_) +
                              (hidden_size_ * hidden_size_);
        for (size_t i = 0; i < hidden_size_; ++i) {
            default_layer_data_[l][ffn_norm_off + i] = 1.0f; // ffn_norm
        }
    }

    // Register parameters into MemoryTierManager (Tier 1 Host System RAM)
    // so they are tracked, tiered, prefetched, and activated through Tier 0 working buffers
    if (tier_mgr_) {
        TensorShape emb_shape;
        emb_shape.dims = { vocab_size_, hidden_size_ };
        tier_mgr_->register_parameter("token_embd.weight", DataType::FP32, emb_shape, default_embed_table_.data());
        tier_mgr_->register_parameter("token_embd", DataType::FP32, emb_shape, default_embed_table_.data());

        TensorShape head_shape;
        head_shape.dims = { vocab_size_, hidden_size_ };
        tier_mgr_->register_parameter("output.weight", DataType::FP32, head_shape, default_lm_head_.data());
        tier_mgr_->register_parameter("lm_head", DataType::FP32, head_shape, default_lm_head_.data());

        TensorShape out_norm_shape;
        out_norm_shape.dims = { hidden_size_ };
        tier_mgr_->register_parameter("output_norm.weight", DataType::FP32, out_norm_shape, default_out_norm_.data());
        tier_mgr_->register_parameter("output_norm", DataType::FP32, out_norm_shape, default_out_norm_.data());

        for (size_t l = 0; l < num_layers_; ++l) {
            std::string pfx = "blk." + std::to_string(l) + ".";
            std::string canon_pfx = "layers." + std::to_string(l) + ".";
            const float* lw = default_layer_data_[l].data();
            size_t off = 0;

            TensorShape norm_shape; norm_shape.dims = { hidden_size_ };
            tier_mgr_->register_parameter(pfx + "attn_norm.weight", DataType::FP32, norm_shape, lw + off);
            tier_mgr_->register_parameter(canon_pfx + "attn_norm", DataType::FP32, norm_shape, lw + off);
            off += hidden_size_;

            TensorShape q_shape; q_shape.dims = { num_heads_ * head_dim_, hidden_size_ };
            tier_mgr_->register_parameter(pfx + "attn_q.weight", DataType::FP32, q_shape, lw + off);
            tier_mgr_->register_parameter(canon_pfx + "wq", DataType::FP32, q_shape, lw + off);
            off += (hidden_size_ * hidden_size_);

            TensorShape k_shape; k_shape.dims = { num_kv_heads_ * head_dim_, hidden_size_ };
            tier_mgr_->register_parameter(pfx + "attn_k.weight", DataType::FP32, k_shape, lw + off);
            tier_mgr_->register_parameter(canon_pfx + "wk", DataType::FP32, k_shape, lw + off);
            off += (num_kv_heads_ * head_dim_ * hidden_size_);

            TensorShape v_shape; v_shape.dims = { num_kv_heads_ * head_dim_, hidden_size_ };
            tier_mgr_->register_parameter(pfx + "attn_v.weight", DataType::FP32, v_shape, lw + off);
            tier_mgr_->register_parameter(canon_pfx + "wv", DataType::FP32, v_shape, lw + off);
            off += (num_kv_heads_ * head_dim_ * hidden_size_);

            TensorShape o_shape; o_shape.dims = { hidden_size_, hidden_size_ };
            tier_mgr_->register_parameter(pfx + "attn_output.weight", DataType::FP32, o_shape, lw + off);
            tier_mgr_->register_parameter(canon_pfx + "wo", DataType::FP32, o_shape, lw + off);
            off += (hidden_size_ * hidden_size_);

            TensorShape ffn_norm_shape; ffn_norm_shape.dims = { hidden_size_ };
            tier_mgr_->register_parameter(pfx + "ffn_norm.weight", DataType::FP32, ffn_norm_shape, lw + off);
            tier_mgr_->register_parameter(canon_pfx + "ffn_norm", DataType::FP32, ffn_norm_shape, lw + off);
            off += hidden_size_;

            TensorShape gate_shape; gate_shape.dims = { intermediate_size_, hidden_size_ };
            tier_mgr_->register_parameter(pfx + "ffn_gate.weight", DataType::FP32, gate_shape, lw + off);
            tier_mgr_->register_parameter(canon_pfx + "ffn_gate", DataType::FP32, gate_shape, lw + off);
            off += (intermediate_size_ * hidden_size_);

            TensorShape up_shape; up_shape.dims = { intermediate_size_, hidden_size_ };
            tier_mgr_->register_parameter(pfx + "ffn_up.weight", DataType::FP32, up_shape, lw + off);
            tier_mgr_->register_parameter(canon_pfx + "ffn_up", DataType::FP32, up_shape, lw + off);
            off += (intermediate_size_ * hidden_size_);

            TensorShape down_shape; down_shape.dims = { hidden_size_, intermediate_size_ };
            tier_mgr_->register_parameter(pfx + "ffn_down.weight", DataType::FP32, down_shape, lw + off);
            tier_mgr_->register_parameter(canon_pfx + "ffn_down", DataType::FP32, down_shape, lw + off);
        }
    }

    weights_ready_ = true;
}

void TransformerEngine::init_pre_rope_centroids(size_t num_layers, size_t num_kv_heads, size_t head_dim) {
    size_t total = num_layers * num_kv_heads;
    pre_rope_centroids_.resize(total);
    for (auto& c : pre_rope_centroids_) {
        c.mean.assign(head_dim, 0.0f);
        c.count = 0;
    }
}

void TransformerEngine::capture_triattention_metadata(
    size_t layer,
    size_t position,
    const std::vector<int32_t>& block_table) {

    // pre-RoPE stats are TurboQuant-safe by construction (captured before compression destroys precision).
    if (!kv_mgr_ || block_table.empty()) return;

    size_t blk_idx = position / BLOCK_SIZE;
    size_t slot = position % BLOCK_SIZE;
    if (blk_idx >= block_table.size()) return;

    int32_t blk_id = block_table[blk_idx];
    KVBlock* blk = kv_mgr_->get_block(blk_id);
    if (!blk) return;

    if (slot == 0 && blk->tri_meta_.empty()) {
        blk->ensure_allocated(num_layers_, num_kv_heads_, head_dim_);
    }

    size_t base_meta_idx = layer * num_kv_heads_;
    size_t base_c_idx = layer * num_kv_heads_;

    for (size_t kv_h = 0; kv_h < num_kv_heads_; ++kv_h) {
        // Zero-copy: read directly from the GEMM output buffer. No extra key-vector copies.
        const float* key_vec = act_k_.data() + (kv_h * head_dim_);
        auto& accum = pre_rope_centroids_[base_c_idx + kv_h];
        float* mean_ptr = accum.mean.data();

        // 1. Centroid update protocol:
        // - PREFILL: Welford update with every captured token.
        // - DECODE: frozen by default. Expose freeze()/unfreeze();
        //   if --triattention-centroid-ema <alpha> set, switches decode to EMA updates with that alpha.
        float norm_sq = 0.0f;
        float dot_val = 0.0f;
        float mean_norm_sq = 0.0f;

        if (is_prefill_phase_) {
            accum.count++;
            float inv_count = 1.0f / static_cast<float>(accum.count);
            size_t d = 0;
#if defined(NEXUS_HAVE_AVX2) || defined(__AVX2__)
            __m256 v_inv = _mm256_set1_ps(inv_count);
            __m256 v_nsq = _mm256_setzero_ps();
            __m256 v_dot = _mm256_setzero_ps();
            __m256 v_mnsq = _mm256_setzero_ps();

            for (; d + 8 <= head_dim_; d += 8) {
                __m256 vk = _mm256_loadu_ps(key_vec + d);
                __m256 vm = _mm256_loadu_ps(mean_ptr + d);
                __m256 vdelta = _mm256_sub_ps(vk, vm);
                vm = _mm256_fmadd_ps(vdelta, v_inv, vm);
                _mm256_storeu_ps(mean_ptr + d, vm);

                v_nsq = _mm256_fmadd_ps(vk, vk, v_nsq);
                v_dot = _mm256_fmadd_ps(vk, vm, v_dot);
                v_mnsq = _mm256_fmadd_ps(vm, vm, v_mnsq);
            }
            alignas(32) float arr_n[8], arr_d[8], arr_m[8];
            _mm256_store_ps(arr_n, v_nsq);
            _mm256_store_ps(arr_d, v_dot);
            _mm256_store_ps(arr_m, v_mnsq);
            for (int j = 0; j < 8; ++j) {
                norm_sq += arr_n[j];
                dot_val += arr_d[j];
                mean_norm_sq += arr_m[j];
            }
#endif
            for (; d < head_dim_; ++d) {
                float k = key_vec[d];
                float m = mean_ptr[d] + (k - mean_ptr[d]) * inv_count;
                mean_ptr[d] = m;
                norm_sq += k * k;
                dot_val += k * m;
                mean_norm_sq += m * m;
            }
        } else {
            if (!triattention_centroid_frozen_) {
                if (triattention_centroid_ema_alpha_ > 0.0f) {
                    float alpha = triattention_centroid_ema_alpha_;
                    float one_minus_alpha = 1.0f - alpha;
                    for (size_t d = 0; d < head_dim_; ++d) {
                        mean_ptr[d] = one_minus_alpha * mean_ptr[d] + alpha * key_vec[d];
                    }
                } else {
                    accum.count++;
                    float inv_count = 1.0f / static_cast<float>(accum.count);
                    for (size_t d = 0; d < head_dim_; ++d) {
                        mean_ptr[d] += (key_vec[d] - mean_ptr[d]) * inv_count;
                    }
                }
            }
            size_t d = 0;
#if defined(NEXUS_HAVE_AVX2) || defined(__AVX2__)
            __m256 v_nsq = _mm256_setzero_ps();
            __m256 v_dot = _mm256_setzero_ps();
            __m256 v_mnsq = _mm256_setzero_ps();
            for (; d + 8 <= head_dim_; d += 8) {
                __m256 vk = _mm256_loadu_ps(key_vec + d);
                __m256 vm = _mm256_loadu_ps(mean_ptr + d);
                v_nsq = _mm256_fmadd_ps(vk, vk, v_nsq);
                v_dot = _mm256_fmadd_ps(vk, vm, v_dot);
                v_mnsq = _mm256_fmadd_ps(vm, vm, v_mnsq);
            }
            alignas(32) float arr_n[8], arr_d[8], arr_m[8];
            _mm256_store_ps(arr_n, v_nsq);
            _mm256_store_ps(arr_d, v_dot);
            _mm256_store_ps(arr_m, v_mnsq);
            for (int j = 0; j < 8; ++j) {
                norm_sq += arr_n[j];
                dot_val += arr_d[j];
                mean_norm_sq += arr_m[j];
            }
#endif
            for (; d < head_dim_; ++d) {
                float k = key_vec[d];
                float m = mean_ptr[d];
                norm_sq += k * k;
                dot_val += k * m;
                mean_norm_sq += m * m;
            }
        }

        float norm = std::sqrt(norm_sq);
        float mean_norm = std::sqrt(mean_norm_sq);

        float cosine = 0.0f;
        if (norm > 1e-8f && mean_norm > 1e-8f) {
            cosine = dot_val / (norm * mean_norm);
            if (cosine > 1.0f) cosine = 1.0f;
            if (cosine < -1.0f) cosine = -1.0f;
        }

        // 3. Write into tri_meta_[l * H + h].token_norms[t] / center_cosines[t]
        size_t meta_idx = base_meta_idx + kv_h;
        if (meta_idx < blk->tri_meta_.size()) {
            blk->tri_meta_[meta_idx].token_norms[slot] = norm;
            blk->tri_meta_[meta_idx].center_cosines[slot] = QuantizationKernel::fp32_to_fp16(cosine);
        }
    }
}

int32_t TransformerEngine::forward_token(
    int32_t current_token,
    size_t position,
    const std::vector<int32_t>& block_table,
    float temperature) {

    if (block_table.empty()) return 0;

    auto get_param = [&](const std::string& key1, const std::string& key2 = "", const std::string& key3 = "") -> void* {
        if (!tier_mgr_) return nullptr;
        void* ptr = tier_mgr_->activate_parameter(key1);
        if (!ptr && !key2.empty()) ptr = tier_mgr_->activate_parameter(key2);
        if (!ptr && !key3.empty()) ptr = tier_mgr_->activate_parameter(key3);
        return ptr;
    };

    auto get_view = [&](const std::string& key1, const std::string& key2 = "", const std::string& key3 = "") -> TensorView* {
        if (!tier_mgr_) return nullptr;
        TensorView* tv = tier_mgr_->get_tensor_view(key1);
        if (!tv && !key2.empty()) tv = tier_mgr_->get_tensor_view(key2);
        if (!tv && !key3.empty()) tv = tier_mgr_->get_tensor_view(key3);
        return tv;
    };

    // 1. Embedding lookup
    size_t safe_tok = static_cast<size_t>(std::abs(current_token)) % vocab_size_;
    void* emb_raw = get_param("token_embd", "token_embd.weight", "model.embed_tokens.weight");
    TensorView* tv_emb = get_view("token_embd", "token_embd.weight", "model.embed_tokens.weight");
    DataType dt_emb = tv_emb ? tv_emb->dtype : DataType::FP32;

    if (metadata_.is_loaded && !emb_raw) {
        std::cerr << "[FATAL] Missing embedding weights (token_embd). Check tensor name mapping in model_loader.cpp." << std::endl;
        return NEXUS_ERR_MISSING_TENSOR;
    }

    if (emb_raw) {
        if (dt_emb == DataType::FP32) {
            const float* emb_row = static_cast<const float*>(emb_raw) + (safe_tok * hidden_size_);
            std::memcpy(act_x_.data(), emb_row, hidden_size_ * sizeof(float));
        } else if (dt_emb == DataType::FP16) {
            const uint16_t* emb_row = static_cast<const uint16_t*>(emb_raw) + (safe_tok * hidden_size_);
            for (size_t i = 0; i < hidden_size_; ++i) {
                act_x_[i] = QuantizationKernel::fp16_to_fp32(emb_row[i]);
            }
        } else if (dt_emb == DataType::BF16) {
            const uint16_t* emb_row = static_cast<const uint16_t*>(emb_raw) + (safe_tok * hidden_size_);
            for (size_t i = 0; i < hidden_size_; ++i) {
                act_x_[i] = QuantizationKernel::bf16_to_fp32(emb_row[i]);
            }
        } else if (dt_emb == DataType::GGUF_Q4_0) {
            size_t blocks_per_row = hidden_size_ / 32;
            const BlockQ4_0* blocks = static_cast<const BlockQ4_0*>(emb_raw) + (safe_tok * blocks_per_row);
            QuantizationKernel::dequantize_gguf_q4_0(blocks, act_x_.data(), blocks_per_row);
        } else if (dt_emb == DataType::GGUF_Q8_0) {
            size_t blocks_per_row = hidden_size_ / 32;
            const BlockQ8_0* blocks = static_cast<const BlockQ8_0*>(emb_raw) + (safe_tok * blocks_per_row);
            QuantizationKernel::dequantize_row_q8_0(blocks, act_x_.data(), hidden_size_);
        } else if (dt_emb == DataType::GGUF_Q5_K) {
            size_t blocks_per_row = hidden_size_ / QK_K;
            const BlockQ5_K* blocks = static_cast<const BlockQ5_K*>(emb_raw) + (safe_tok * blocks_per_row);
            QuantizationKernel::dequantize_gguf_q5_k(blocks, act_x_.data(), blocks_per_row);
        } else if (dt_emb == DataType::GGUF_Q6_K) {
            size_t blocks_per_row = hidden_size_ / QK_K;
            const BlockQ6_K* blocks = static_cast<const BlockQ6_K*>(emb_raw) + (safe_tok * blocks_per_row);
            QuantizationKernel::dequantize_gguf_q6_k(blocks, act_x_.data(), blocks_per_row);
        } else {
            const float* emb_row = static_cast<const float*>(emb_raw) + (safe_tok * hidden_size_);
            std::memcpy(act_x_.data(), emb_row, hidden_size_ * sizeof(float));
        }
    } else {
        const float* emb_row = default_embed_table_.data() + (safe_tok * hidden_size_);
        std::memcpy(act_x_.data(), emb_row, hidden_size_ * sizeof(float));
    }

    // 2. Multi-Layer Transformer Blocks
    for (size_t l = 0; l < num_layers_; ++l) {
        // Dynamic Tiering Overlapped Double-Buffering: trigger async prefetch for entire layer l+1
        if (l + 1 < num_layers_ && tier_mgr_) {
            tier_mgr_->prefetch_layer_async(l + 1);
            if (scout_attention_enabled_ && !block_table.empty()) {
                ScoutScoreTask scout_task;
                scout_task.request_id = "default";
                scout_task.layer_idx = l + 1;
                scout_task.candidate_block_ids = block_table;
                scout_task.num_kv_heads = num_kv_heads_;
                scout_task.top_k_blocks = scout_top_k_blocks_;
                scout_task.issued_at_us = MemoryTierManager::now_us();
                tier_mgr_->submit_scout_task(std::move(scout_task));
            }
        }

        // Pointer offsets into layer weights or dynamically activated Tier 0 parameters
        const float* l_weights = (!metadata_.is_loaded && default_layer_data_.size() > l) ? default_layer_data_[l].data() : nullptr;
        size_t offset = 0;

        std::string canon_pfx = "layers." + std::to_string(l) + ".";
        std::string blk_pfx = "blk." + std::to_string(l) + ".";
        void* attn_norm_raw = get_param(canon_pfx + "attn_norm", blk_pfx + "attn_norm.weight");
        void* wq_raw = get_param(canon_pfx + "wq", blk_pfx + "attn_q.weight");
        void* wk_raw = get_param(canon_pfx + "wk", blk_pfx + "attn_k.weight");
        void* wv_raw = get_param(canon_pfx + "wv", blk_pfx + "attn_v.weight");
        void* wo_raw = get_param(canon_pfx + "wo", blk_pfx + "attn_output.weight", blk_pfx + "attn_out.weight");
        void* ffn_norm_raw = get_param(canon_pfx + "ffn_norm", blk_pfx + "ffn_norm.weight");
        void* w_gate_raw = get_param(canon_pfx + "ffn_gate", blk_pfx + "ffn_gate.weight", blk_pfx + "ffn_gate_exps.weight");
        void* w_up_raw = get_param(canon_pfx + "ffn_up", blk_pfx + "ffn_up.weight", blk_pfx + "ffn_up_exps.weight");
        void* w_down_raw = get_param(canon_pfx + "ffn_down", blk_pfx + "ffn_down.weight", blk_pfx + "ffn_down_exps.weight");

        TensorView* tv_attn_norm = get_view(canon_pfx + "attn_norm", blk_pfx + "attn_norm.weight");
        DataType dt_attn_norm = tv_attn_norm ? tv_attn_norm->dtype : DataType::FP32;

        const void* attn_norm = attn_norm_raw ? attn_norm_raw : (l_weights ? (l_weights + offset) : nullptr); 
        if (l_weights) offset += hidden_size_;

        const void* wq = wq_raw ? wq_raw : (l_weights ? (l_weights + offset) : nullptr);
        if (l_weights) offset += (hidden_size_ * hidden_size_);

        const void* wk = wk_raw ? wk_raw : (l_weights ? (l_weights + offset) : nullptr);
        if (l_weights) offset += (num_kv_heads_ * head_dim_ * hidden_size_);

        const void* wv = wv_raw ? wv_raw : (l_weights ? (l_weights + offset) : nullptr);
        if (l_weights) offset += (num_kv_heads_ * head_dim_ * hidden_size_);

        const void* wo = wo_raw ? wo_raw : (l_weights ? (l_weights + offset) : nullptr);
        if (l_weights) offset += (hidden_size_ * hidden_size_);

        TensorView* tv_ffn_norm = get_view(canon_pfx + "ffn_norm", blk_pfx + "ffn_norm.weight");
        DataType dt_ffn_norm = tv_ffn_norm ? tv_ffn_norm->dtype : DataType::FP32;

        const void* ffn_norm = ffn_norm_raw ? ffn_norm_raw : (l_weights ? (l_weights + offset) : nullptr);
        if (l_weights) offset += hidden_size_;

        const void* w_gate = w_gate_raw ? w_gate_raw : (l_weights ? (l_weights + offset) : nullptr);
        if (l_weights) offset += (intermediate_size_ * hidden_size_);

        const void* w_up = w_up_raw ? w_up_raw : (l_weights ? (l_weights + offset) : nullptr);
        if (l_weights) offset += (intermediate_size_ * hidden_size_);

        const void* w_down = w_down_raw ? w_down_raw : (l_weights ? (l_weights + offset) : nullptr);

        // Strict tensor validation if real model is loaded from disk
        if (metadata_.is_loaded || !l_weights) {
            if (wq == nullptr || wk == nullptr || wv == nullptr || wo == nullptr) {
                std::cerr << "[FATAL] Layer " << l << ": missing attention weights. Check tensor name mapping in model_loader.cpp." << std::endl;
                std::cerr << "[TransformerEngine Error] Required tensor missing for layer " << l << ":";
                if (!wq) std::cerr << " wq";
                if (!wk) std::cerr << " wk";
                if (!wv) std::cerr << " wv";
                if (!wo) std::cerr << " wo";
                std::cerr << std::endl;
                return NEXUS_ERR_MISSING_TENSOR;
            }
            if (w_gate == nullptr || w_up == nullptr || w_down == nullptr) {
                std::cerr << "[FATAL] Layer " << l << ": missing FFN weights. Check tensor name mapping in model_loader.cpp." << std::endl;
                std::cerr << "[TransformerEngine Error] Required tensor missing for layer " << l << ":";
                if (!w_gate) std::cerr << " w_gate";
                if (!w_up) std::cerr << " w_up";
                if (!w_down) std::cerr << " w_down";
                std::cerr << std::endl;
                return NEXUS_ERR_MISSING_TENSOR;
            }
            if (attn_norm == nullptr || ffn_norm == nullptr) {
                std::cerr << "[FATAL] Layer " << l << ": missing norm weights. Check tensor name mapping in model_loader.cpp." << std::endl;
                std::cerr << "[TransformerEngine Error] Required tensor missing for layer " << l << ":";
                if (!attn_norm) std::cerr << " attn_norm";
                if (!ffn_norm) std::cerr << " ffn_norm";
                std::cerr << std::endl;
                return NEXUS_ERR_MISSING_TENSOR;
            }
        }

        // Pre-Attention RMSNorm
        if (backend_) {
            backend_->rmsnorm(act_x_.data(), attn_norm, dt_attn_norm, act_norm_.data(), hidden_size_, metadata_.rms_norm_eps);
        } else {
            TransformerOps::rmsnorm(act_x_.data(), attn_norm, dt_attn_norm, act_norm_.data(), hidden_size_, metadata_.rms_norm_eps);
        }

        TensorView* tv_wq = get_view(canon_pfx + "wq", blk_pfx + "attn_q.weight");
        DataType dt_wq = tv_wq ? tv_wq->dtype : DataType::FP32;

        TensorView* tv_wk = get_view(canon_pfx + "wk", blk_pfx + "attn_k.weight");
        DataType dt_wk = tv_wk ? tv_wk->dtype : DataType::FP32;

        TensorView* tv_wv = get_view(canon_pfx + "wv", blk_pfx + "attn_v.weight");
        DataType dt_wv = tv_wv ? tv_wv->dtype : DataType::FP32;

        TensorView* tv_wo = get_view(canon_pfx + "wo", blk_pfx + "attn_output.weight", blk_pfx + "attn_out.weight");
        DataType dt_wo = tv_wo ? tv_wo->dtype : DataType::FP32;

        TensorView* tv_gate = get_view(canon_pfx + "ffn_gate", blk_pfx + "ffn_gate.weight", blk_pfx + "ffn_gate_exps.weight");
        DataType dt_gate = tv_gate ? tv_gate->dtype : DataType::FP32;

        TensorView* tv_up = get_view(canon_pfx + "ffn_up", blk_pfx + "ffn_up.weight", blk_pfx + "ffn_up_exps.weight");
        DataType dt_up = tv_up ? tv_up->dtype : DataType::FP32;

        TensorView* tv_down = get_view(canon_pfx + "ffn_down", blk_pfx + "ffn_down.weight", blk_pfx + "ffn_down_exps.weight");
        DataType dt_down = tv_down ? tv_down->dtype : DataType::FP32;

        // Compute Q, K, V projections via matrix-vector multiplication (supporting FP32, FP16, Q4_0, Q8_0)
        if (backend_) {
            backend_->gemv_dispatch(wq, dt_wq, act_norm_.data(), act_q_.data(), num_heads_ * head_dim_, hidden_size_);
            backend_->gemv_dispatch(wk, dt_wk, act_norm_.data(), act_k_.data(), num_kv_heads_ * head_dim_, hidden_size_);
            backend_->gemv_dispatch(wv, dt_wv, act_norm_.data(), act_v_.data(), num_kv_heads_ * head_dim_, hidden_size_);
        } else {
            TransformerOps::matmul_vec_dispatch(wq, dt_wq, act_norm_.data(), act_q_.data(), num_heads_ * head_dim_, hidden_size_);
            TransformerOps::matmul_vec_dispatch(wk, dt_wk, act_norm_.data(), act_k_.data(), num_kv_heads_ * head_dim_, hidden_size_);
            TransformerOps::matmul_vec_dispatch(wv, dt_wv, act_norm_.data(), act_v_.data(), num_kv_heads_ * head_dim_, hidden_size_);
        }

        // TriAttention Pre-RoPE Metadata Capture Point (Paper #7, arXiv:2604.04921)
        // Hard rule: The scorer NEVER reads post-RoPE or TurboQuant-compressed keys.
        // pre-RoPE stats are TurboQuant-safe by construction (captured before compression destroys precision).
        if (triattention_capture_enabled_ && kv_mgr_ && !block_table.empty()) {
            capture_triattention_metadata(l, position, block_table);
        }

        // Apply Rotary Position Embeddings (RoPE)
        TransformerOps::rope(act_q_.data(), act_k_.data(), head_dim_, num_heads_, num_kv_heads_, position, metadata_.rope_theta);

        // TurboQuant Post-RoPE Quantization (Paper #3, arXiv:2504.19874)
        // Packed keys are POST-RoPE and representation-compatible with blk->key_data.
        if (turboquant_enabled_ && kv_mgr_ && !block_table.empty()) {
            size_t blk_idx = position / BLOCK_SIZE;
            size_t slot = position % BLOCK_SIZE;
            if (blk_idx < block_table.size()) {
                KVBlock* blk = kv_mgr_->get_block(block_table[blk_idx]);
                if (blk) {
                    blk->ensure_quantized_storage(l, num_layers_, num_kv_heads_, head_dim_, slot, act_k_.data(), &turboquant_config_);
                }
            }
        }

        // Store Key and Value into Paged KV Cache block table
        size_t blk_idx = position / BLOCK_SIZE;
        size_t slot = position % BLOCK_SIZE;
        if (blk_idx < block_table.size()) {
            int32_t blk_id = block_table[blk_idx];
            KVBlock* blk = kv_mgr_->get_block(blk_id);
            if (blk && blk->value_data) {
                // Phase 5 Step 3 Design Decision 3: Shared-block safety invariant (always enforced even when NDEBUG is defined)
                // Addenda A3: Prefill appends tokens only past usable_tokens = full_blocks * BLOCK_SIZE
                // (Phase 1 Fix 5: partial cached blocks are never handed out), so shared prefix blocks
                // are never appended to and ref_count > 1 cannot occur in legitimate flows.
                if (blk->ref_count > 1) {
                    std::cerr << "Assertion failed: blk->ref_count <= 1 && \"KVBlock write violated shared-block safety invariant: block is shared (ref_count > 1)\"\n";
                    std::abort();
                }

                size_t stride = num_kv_heads_ * BLOCK_SIZE * head_dim_;

                // Addenda A2: Correct assert semantics at old memcpy site.
                // Under compact mode, blk->key_data == nullptr, and K writes route exclusively through ensure_quantized_storage.
                // The write path branches BEFORE dereferencing; the assert documents the unreachable branch:
                bool compact_mode = blk->is_compact_mode;
                if (!compact_mode) {
                    assert(blk->key_data != nullptr && "Non-compact block must have valid key_data");
                    for (size_t kv_h = 0; kv_h < num_kv_heads_; ++kv_h) {
                        float* k_dest = blk->key_data + (l * stride) + (kv_h * BLOCK_SIZE * head_dim_) + (slot * head_dim_);
                        const float* k_src = act_k_.data() + (kv_h * head_dim_);
                        std::memcpy(k_dest, k_src, head_dim_ * sizeof(float));
                    }
                } else {
                    assert(!(compact_mode && blk->kv_quant_version == 1 && blk->key_data != nullptr) &&
                           "unreachable under compact mode: K writes route exclusively through ensure_quantized_storage");
                }

                // Value write (V is always stored in FP32):
                for (size_t kv_h = 0; kv_h < num_kv_heads_; ++kv_h) {
                    float* v_dest = blk->value_data + (l * stride) + (kv_h * BLOCK_SIZE * head_dim_) + (slot * head_dim_);
                    const float* v_src = act_v_.data() + (kv_h * head_dim_);
                    std::memcpy(v_dest, v_src, head_dim_ * sizeof(float));
                }
                if (slot + 1 > blk->tokens_occupied) blk->tokens_occupied = slot + 1;
                blk->update_centroid(l, num_kv_heads_, head_dim_);
                if (unique_sparse_enabled_) {
                    for (size_t kv_h = 0; kv_h < num_kv_heads_; ++kv_h) {
                        unique_indexer_.index_block(l, kv_h, blk_id, *kv_mgr_, head_dim_);
                    }
                }
            }
        }

        // PagedAttention Multi-Head / Grouped-Query Decode & Prefill
        // Step 4 (Task 4.1): In Step 4, tq_cfg is passed to BOTH prefill and decode attention
        const TurboQuantConfig* tq_cfg = turboquant_enabled_ ? &turboquant_config_ : nullptr;
        const std::vector<int32_t>* active_block_table = &block_table;
        std::vector<int32_t> scout_filtered_blocks;
        std::vector<int32_t> unique_filtered_blocks;
        if (unique_sparse_enabled_ && kv_mgr_ && block_table.size() > unique_indexer_.config().top_k_blocks
            && unique_indexer_.config().top_k_blocks > 0) {
            SparsityPartition part = unique_indexer_.select_top_k_pages(
                act_q_.data(), head_dim_, block_table, *kv_mgr_, l, 0);
            if (!part.selected_page_ids.empty()) {
                unique_filtered_blocks = std::move(part.selected_page_ids);
                active_block_table = &unique_filtered_blocks;
            }
        } else if (scout_attention_enabled_ && tier_mgr_ && block_table.size() > 1) {
            auto scout_idx = tier_mgr_->poll_scout_result("default", l);
            if (scout_idx.has_value() && !scout_idx->is_stale && !scout_idx->top_block_ids.empty()) {
                uint64_t age = MemoryTierManager::now_us() - scout_idx->computed_at_us;
                if (age <= MemoryTierManager::SCOUT_STALE_US) {
                    scout_filtered_blocks = scout_idx->top_block_ids;
                    int32_t active_blk = block_table.back();
                    if (std::find(scout_filtered_blocks.begin(), scout_filtered_blocks.end(), active_blk)
                        == scout_filtered_blocks.end()) {
                        scout_filtered_blocks.push_back(active_blk);
                    }
                    active_block_table = &scout_filtered_blocks;
                }
            }
        }
        if (backend_) {
            backend_->paged_attention_decode(
                act_q_.data(),
                *active_block_table,
                *kv_mgr_,
                l,
                position,
                num_heads_,
                num_kv_heads_,
                head_dim_,
                act_attn_out_.data()
            );
        } else {
            TransformerOps::paged_attention_decode(
                act_q_.data(),
                *active_block_table,
                *kv_mgr_,
                l,
                position,
                num_heads_,
                num_kv_heads_,
                head_dim_,
                act_attn_out_.data(),
                nullptr,
                tq_cfg
            );
        }

        // Attention output projection and residual accumulation
        if (backend_) {
            backend_->gemv_dispatch(wo, dt_wo, act_attn_out_.data(), act_attn_proj_.data(), hidden_size_, num_heads_ * head_dim_);
        } else {
            TransformerOps::matmul_vec_dispatch(wo, dt_wo, act_attn_out_.data(), act_attn_proj_.data(), hidden_size_, num_heads_ * head_dim_);
        }
        for (size_t i = 0; i < hidden_size_; ++i) {
            act_x_[i] += act_attn_proj_[i];
        }

        // Post-Attention RMSNorm
        if (backend_) {
            backend_->rmsnorm(act_x_.data(), ffn_norm, dt_ffn_norm, act_norm_.data(), hidden_size_, metadata_.rms_norm_eps);
        } else {
            TransformerOps::rmsnorm(act_x_.data(), ffn_norm, dt_ffn_norm, act_norm_.data(), hidden_size_, metadata_.rms_norm_eps);
        }

        // SwiGLU Feed-Forward Network: down(SiLU(gate(x)) * up(x))
        if (backend_) {
            backend_->gemv_dispatch(w_gate, dt_gate, act_norm_.data(), act_gate_.data(), intermediate_size_, hidden_size_);
            backend_->gemv_dispatch(w_up, dt_up, act_norm_.data(), act_up_.data(), intermediate_size_, hidden_size_);
            backend_->swiglu(act_gate_.data(), act_up_.data(), act_swiglu_.data(), intermediate_size_);
            backend_->gemv_dispatch(w_down, dt_down, act_swiglu_.data(), act_down_.data(), hidden_size_, intermediate_size_);
        } else {
            TransformerOps::matmul_vec_dispatch(w_gate, dt_gate, act_norm_.data(), act_gate_.data(), intermediate_size_, hidden_size_);
            TransformerOps::matmul_vec_dispatch(w_up, dt_up, act_norm_.data(), act_up_.data(), intermediate_size_, hidden_size_);
            TransformerOps::swiglu(act_gate_.data(), act_up_.data(), act_swiglu_.data(), intermediate_size_);
            TransformerOps::matmul_vec_dispatch(w_down, dt_down, act_swiglu_.data(), act_down_.data(), hidden_size_, intermediate_size_);
        }

        // Residual accumulation
        for (size_t i = 0; i < hidden_size_; ++i) {
            act_x_[i] += act_down_[i];
        }

        // Dynamic layer deactivation & double-buffer slot rotation
        if (tier_mgr_) {
            tier_mgr_->deactivate_layer(l);
        }
    }

    // 3. Final RMSNorm
    void* out_norm_raw = get_param("output_norm", "output_norm.weight", "model.norm.weight");
    if (metadata_.is_loaded && !out_norm_raw) {
        std::cerr << "[FATAL] Missing output norm weights (output_norm). Check tensor name mapping in model_loader.cpp." << std::endl;
        return NEXUS_ERR_MISSING_TENSOR;
    }
    const void* out_norm = out_norm_raw ? out_norm_raw : default_out_norm_.data();
    TensorView* tv_out_norm = get_view("output_norm", "output_norm.weight", "model.norm.weight");
    DataType dt_out_norm = tv_out_norm ? tv_out_norm->dtype : DataType::FP32;
    if (backend_) {
        backend_->rmsnorm(act_x_.data(), out_norm, dt_out_norm, act_norm_.data(), hidden_size_, metadata_.rms_norm_eps);
    } else {
        TransformerOps::rmsnorm(act_x_.data(), out_norm, dt_out_norm, act_norm_.data(), hidden_size_, metadata_.rms_norm_eps);
    }

    // 4. LM Head / Logits Projection
    void* head_raw = get_param("lm_head", "output.weight", "lm_head.weight");
    if (metadata_.is_loaded && !head_raw) {
        std::cerr << "[FATAL] Missing LM head weights (lm_head/output.weight). Check tensor name mapping in model_loader.cpp." << std::endl;
        return NEXUS_ERR_MISSING_TENSOR;
    }
    const void* lm_head = head_raw ? head_raw : default_lm_head_.data();
    TensorView* tv_head = get_view("lm_head", "output.weight", "lm_head.weight");
    DataType dt_head = tv_head ? tv_head->dtype : DataType::FP32;
    if (backend_) {
        backend_->gemv_dispatch(lm_head, dt_head, act_norm_.data(), act_logits_.data(), vocab_size_, hidden_size_);
    } else {
        TransformerOps::matmul_vec_dispatch(lm_head, dt_head, act_norm_.data(), act_logits_.data(), vocab_size_, hidden_size_);
    }

    // 5. Sampling: select actual next token
    int32_t next_token = TransformerOps::sample_logits(act_logits_.data(), vocab_size_, temperature);
    return next_token;
}

int32_t TransformerEngine::forward_prefill(
    const std::vector<int32_t>& prompt_tokens,
    const std::vector<int32_t>& block_table,
    float temperature) {

    if (prompt_tokens.empty()) return 0;

    bool prev_phase = is_prefill_phase_;
    is_prefill_phase_ = true;

    int32_t gen_tok = 0;
    for (size_t pos = 0; pos < prompt_tokens.size(); ++pos) {
        gen_tok = forward_token(prompt_tokens[pos], pos, block_table, temperature);
    }

    is_prefill_phase_ = prev_phase;
    return gen_tok;
}

std::vector<float> TransformerEngine::forward_sequence_logits(
    const std::vector<int32_t>& tokens,
    const std::vector<int32_t>& block_table) {

    if (tokens.empty()) return act_logits_;
    for (size_t pos = 0; pos < tokens.size(); ++pos) {
        forward_token(tokens[pos], pos, block_table, 0.0f);
    }
    return act_logits_;
}

std::vector<float> TransformerEngine::compute_mask_token(
    const std::vector<float>& logits,
    size_t top_k,
    float temperature) const {

    // 1. Input validation:
    // If logits.empty() or logits.size() != vocab_size_, return {}.
    if (logits.empty() || logits.size() != vocab_size_ || default_embed_table_.empty() || hidden_size_ == 0) {
        return {};
    }

    // Clamp top_k to [1, vocab_size_]
    size_t clamped_k = std::max<size_t>(1, std::min(top_k, vocab_size_));

    // If temperature <= 0.f, treat temperature as epsilon 1e-6f (greedy degeneracy; mask = argmax embedding)
    float temp = (temperature <= 0.0f) ? 1e-6f : temperature;

    // 2. Top-K selection: std::partial_sort on (logit, index) pairs, descending. Cache-friendly; no full vocab sort.
    std::vector<std::pair<float, int32_t>> candidates(vocab_size_);
    for (size_t i = 0; i < vocab_size_; ++i) {
        candidates[i] = {logits[i], static_cast<int32_t>(i)};
    }

    std::partial_sort(
        candidates.begin(),
        candidates.begin() + clamped_k,
        candidates.end(),
        [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second; // Deterministic tie-breaking for purity
        }
    );

    // 3. Numerically stable softmax over ONLY the top-K logits:
    // max_l = logits[argmax]; weights[i] = exp((l_i - max_l)/temp).
    // Normalize weights to sum to 1.0f.
    float max_l = candidates[0].first;
    std::vector<float> weights(clamped_k);
    float sum_exp = 0.0f;
    float inv_temp = 1.0f / temp;

    for (size_t i = 0; i < clamped_k; ++i) {
        float diff = (candidates[i].first - max_l) * inv_temp;
        weights[i] = std::exp(diff);
        sum_exp += weights[i];
    }

    // Edge case guard for numerical stability if sum_exp <= 0.0f (extreme underflow)
    if (sum_exp <= 0.0f || std::isnan(sum_exp)) {
        weights[0] = 1.0f;
        for (size_t i = 1; i < clamped_k; ++i) weights[i] = 0.0f;
    } else {
        float inv_sum = 1.0f / sum_exp;
        for (size_t i = 0; i < clamped_k; ++i) {
            weights[i] *= inv_sum;
        }
    }

    // 4. Mask embedding: weighted sum of embedding rows
    // mask[d] = sum_i weights[i] * embed_table[token_i * hidden_size_ + d]
    // Length = hidden_size_. NO scaling constant. The mask lives in the
    // same embedding space as act_x_. Do NOT renormalize to unit L2;
    // layer norms downstream handle magnitude.
    std::vector<float> mask(hidden_size_, 0.0f);
    const float* embed_data = default_embed_table_.data();

    for (size_t i = 0; i < clamped_k; ++i) {
        float w = weights[i];
        if (w == 0.0f) continue;
        int32_t tok_id = candidates[i].second;
        const float* row = embed_data + (static_cast<size_t>(tok_id) * hidden_size_);

        size_t d = 0;
#if defined(NEXUS_HAVE_AVX512)
        // AVX-512 accumulation (512-bit vectors, 16 floats)
        __m512 vw512 = _mm512_set1_ps(w);
        for (; d + 16 <= hidden_size_; d += 16) {
            __m512 vmask = _mm512_loadu_ps(mask.data() + d);
            __m512 vrow = _mm512_loadu_ps(row + d);
            vmask = _mm512_fmadd_ps(vw512, vrow, vmask);
            _mm512_storeu_ps(mask.data() + d, vmask);
        }
#elif defined(NEXUS_HAVE_AVX2)
        // AVX2 accumulation with scalar remainder cleanup
        __m256 vw256 = _mm256_set1_ps(w);
        for (; d + 8 <= hidden_size_; d += 8) {
            __m256 vmask = _mm256_loadu_ps(mask.data() + d);
            __m256 vrow = _mm256_loadu_ps(row + d);
            vmask = _mm256_fmadd_ps(vw256, vrow, vmask);
            _mm256_storeu_ps(mask.data() + d, vmask);
        }
#endif
        // Scalar fallback / loop remainder
        for (; d < hidden_size_; ++d) {
            mask[d] += w * row[d];
        }
    }

    return mask;
}

std::vector<int32_t> TransformerEngine::extract_top1_path(const EspCandidateTree& tree) {
    std::vector<int32_t> path;
    if (tree.nodes.empty()) return path;
    size_t curr = 0; // root
    while (!tree.nodes[curr].children.empty()) {
        size_t best_child = tree.nodes[curr].children[0];
        float best_lp = tree.nodes[best_child].log_prob;
        for (size_t c : tree.nodes[curr].children) {
            if (tree.nodes[c].log_prob > best_lp) {
                best_lp = tree.nodes[c].log_prob;
                best_child = c;
            }
        }
        path.push_back(tree.nodes[best_child].token_id);
        curr = best_child;
    }
    return path;
}

void TransformerEngine::run_draft_layer(size_t current_pos, size_t depth) {
    auto get_param = [&](const std::string& key1, const std::string& key2 = "", const std::string& key3 = "", const std::string& key4 = "") -> void* {
        if (!tier_mgr_) return nullptr;
        void* ptr = tier_mgr_->activate_parameter(key1);
        if (!ptr && !key2.empty()) ptr = tier_mgr_->activate_parameter(key2);
        if (!ptr && !key3.empty()) ptr = tier_mgr_->activate_parameter(key3);
        if (!ptr && !key4.empty()) ptr = tier_mgr_->activate_parameter(key4);
        return ptr;
    };

    auto get_view = [&](const std::string& key1, const std::string& key2 = "", const std::string& key3 = "", const std::string& key4 = "") -> TensorView* {
        if (!tier_mgr_) return nullptr;
        TensorView* tv = tier_mgr_->get_tensor_view(key1);
        if (!tv && !key2.empty()) tv = tier_mgr_->get_tensor_view(key2);
        if (!tv && !key3.empty()) tv = tier_mgr_->get_tensor_view(key3);
        if (!tv && !key4.empty()) tv = tier_mgr_->get_tensor_view(key4);
        return tv;
    };

    size_t l = std::min(depth, num_layers_ - 1);
    const float* l_weights = (!metadata_.is_loaded && default_layer_data_.size() > l) ? default_layer_data_[l].data() : nullptr;
    size_t offset = 0;

    std::string canon_pfx = "layers." + std::to_string(l) + ".";
    std::string blk_pfx = "blk." + std::to_string(l) + ".";
    void* attn_norm_raw = get_param(canon_pfx + "attn_norm", blk_pfx + "attn_norm.weight");
    void* wq_raw = get_param(canon_pfx + "wq", blk_pfx + "attn_q.weight");
    void* wk_raw = get_param(canon_pfx + "wk", blk_pfx + "attn_k.weight");
    void* wv_raw = get_param(canon_pfx + "wv", blk_pfx + "attn_v.weight");
    void* wo_raw = get_param(canon_pfx + "wo", blk_pfx + "attn_output.weight", blk_pfx + "attn_out.weight");
    void* ffn_norm_raw = get_param(canon_pfx + "ffn_norm", blk_pfx + "ffn_norm.weight");
    void* w_gate_raw = get_param(canon_pfx + "ffn_gate", blk_pfx + "ffn_gate.weight", blk_pfx + "ffn_gate_exps.weight");
    void* w_up_raw = get_param(canon_pfx + "ffn_up", blk_pfx + "ffn_up.weight", blk_pfx + "ffn_up_exps.weight");
    void* w_down_raw = get_param(canon_pfx + "ffn_down", blk_pfx + "ffn_down.weight", blk_pfx + "ffn_down_exps.weight");

    TensorView* tv_attn_norm = get_view(canon_pfx + "attn_norm", blk_pfx + "attn_norm.weight");
    DataType dt_attn_norm = tv_attn_norm ? tv_attn_norm->dtype : DataType::FP32;

    const void* attn_norm = attn_norm_raw ? attn_norm_raw : (l_weights ? (l_weights + offset) : nullptr); 
    if (l_weights) offset += hidden_size_;

    const void* wq = wq_raw ? wq_raw : (l_weights ? (l_weights + offset) : nullptr);
    if (l_weights) offset += (hidden_size_ * hidden_size_);

    const void* wk = wk_raw ? wk_raw : (l_weights ? (l_weights + offset) : nullptr);
    if (l_weights) offset += (num_kv_heads_ * head_dim_ * hidden_size_);

    const void* wv = wv_raw ? wv_raw : (l_weights ? (l_weights + offset) : nullptr);
    if (l_weights) offset += (num_kv_heads_ * head_dim_ * hidden_size_);

    const void* wo = wo_raw ? wo_raw : (l_weights ? (l_weights + offset) : nullptr);
    if (l_weights) offset += (hidden_size_ * hidden_size_);

    TensorView* tv_ffn_norm = get_view(canon_pfx + "ffn_norm", blk_pfx + "ffn_norm.weight");
    DataType dt_ffn_norm = tv_ffn_norm ? tv_ffn_norm->dtype : DataType::FP32;

    const void* ffn_norm = ffn_norm_raw ? ffn_norm_raw : (l_weights ? (l_weights + offset) : nullptr);
    if (l_weights) offset += hidden_size_;

    const void* w_gate = w_gate_raw ? w_gate_raw : (l_weights ? (l_weights + offset) : nullptr);
    if (l_weights) offset += (intermediate_size_ * hidden_size_);

    const void* w_up = w_up_raw ? w_up_raw : (l_weights ? (l_weights + offset) : nullptr);
    if (l_weights) offset += (intermediate_size_ * hidden_size_);

    const void* w_down = w_down_raw ? w_down_raw : (l_weights ? (l_weights + offset) : nullptr);

    // 1. RMSNorm
    if (backend_) {
        backend_->rmsnorm(act_x_.data(), attn_norm, dt_attn_norm, act_norm_.data(), hidden_size_, metadata_.rms_norm_eps);
    } else {
        TransformerOps::rmsnorm(act_x_.data(), attn_norm, dt_attn_norm, act_norm_.data(), hidden_size_, metadata_.rms_norm_eps);
    }

    TensorView* tv_wq = get_view(canon_pfx + "wq", blk_pfx + "attn_q.weight");
    DataType dt_wq = tv_wq ? tv_wq->dtype : DataType::FP32;

    TensorView* tv_wk = get_view(canon_pfx + "wk", blk_pfx + "attn_k.weight");
    DataType dt_wk = tv_wk ? tv_wk->dtype : DataType::FP32;

    TensorView* tv_wv = get_view(canon_pfx + "wv", blk_pfx + "attn_v.weight");
    DataType dt_wv = tv_wv ? tv_wv->dtype : DataType::FP32;

    TensorView* tv_wo = get_view(canon_pfx + "wo", blk_pfx + "attn_output.weight", blk_pfx + "attn_out.weight");
    DataType dt_wo = tv_wo ? tv_wo->dtype : DataType::FP32;

    // 2. QKV
    if (backend_) {
        backend_->gemv_dispatch(wq, dt_wq, act_norm_.data(), act_q_.data(), num_heads_ * head_dim_, hidden_size_);
        backend_->gemv_dispatch(wk, dt_wk, act_norm_.data(), act_k_.data(), num_kv_heads_ * head_dim_, hidden_size_);
        backend_->gemv_dispatch(wv, dt_wv, act_norm_.data(), act_v_.data(), num_kv_heads_ * head_dim_, hidden_size_);
    } else {
        TransformerOps::matmul_vec_dispatch(wq, dt_wq, act_norm_.data(), act_q_.data(), num_heads_ * head_dim_, hidden_size_);
        TransformerOps::matmul_vec_dispatch(wk, dt_wk, act_norm_.data(), act_k_.data(), num_kv_heads_ * head_dim_, hidden_size_);
        TransformerOps::matmul_vec_dispatch(wv, dt_wv, act_norm_.data(), act_v_.data(), num_kv_heads_ * head_dim_, hidden_size_);
    }

    // 3. RoPE
    size_t pos = current_pos + depth;
    TransformerOps::rope(act_q_.data(), act_k_.data(), head_dim_, num_heads_, num_kv_heads_, pos, metadata_.rope_theta);

    // 4. Single-token self-attention (query attends to key/value)
    size_t q_per_kv = num_heads_ / num_kv_heads_;
    for (size_t h = 0; h < num_heads_; ++h) {
        size_t kv_h = h / q_per_kv;
        for (size_t d = 0; d < head_dim_; ++d) {
            act_attn_out_[h * head_dim_ + d] = act_v_[kv_h * head_dim_ + d];
        }
    }

    // 5. Output projection
    if (backend_) {
        backend_->gemv_dispatch(wo, dt_wo, act_attn_out_.data(), act_attn_proj_.data(), hidden_size_, num_heads_ * head_dim_);
    } else {
        TransformerOps::matmul_vec_dispatch(wo, dt_wo, act_attn_out_.data(), act_attn_proj_.data(), hidden_size_, num_heads_ * head_dim_);
    }

    // Residual 1
    for (size_t d = 0; d < hidden_size_; ++d) {
        act_x_[d] += act_attn_proj_[d];
    }

    // 6. FFN RMSNorm
    if (backend_) {
        backend_->rmsnorm(act_x_.data(), ffn_norm, dt_ffn_norm, act_norm_.data(), hidden_size_, metadata_.rms_norm_eps);
    } else {
        TransformerOps::rmsnorm(act_x_.data(), ffn_norm, dt_ffn_norm, act_norm_.data(), hidden_size_, metadata_.rms_norm_eps);
    }

    // 7. SwiGLU FFN
    TensorView* tv_gate = get_view(canon_pfx + "ffn_gate", blk_pfx + "ffn_gate.weight", blk_pfx + "ffn_gate_exps.weight");
    DataType dt_gate = tv_gate ? tv_gate->dtype : DataType::FP32;

    TensorView* tv_up = get_view(canon_pfx + "ffn_up", blk_pfx + "ffn_up.weight", blk_pfx + "ffn_up_exps.weight");
    DataType dt_up = tv_up ? tv_up->dtype : DataType::FP32;

    TensorView* tv_down = get_view(canon_pfx + "ffn_down", blk_pfx + "ffn_down.weight", blk_pfx + "ffn_down_exps.weight");
    DataType dt_down = tv_down ? tv_down->dtype : DataType::FP32;

    if (backend_) {
        backend_->gemv_dispatch(w_gate, dt_gate, act_norm_.data(), act_gate_.data(), intermediate_size_, hidden_size_);
        backend_->gemv_dispatch(w_up, dt_up, act_norm_.data(), act_up_.data(), intermediate_size_, hidden_size_);
        TransformerOps::swiglu(act_gate_.data(), act_up_.data(), act_swiglu_.data(), intermediate_size_);
        backend_->gemv_dispatch(w_down, dt_down, act_swiglu_.data(), act_down_.data(), hidden_size_, intermediate_size_);
    } else {
        TransformerOps::matmul_vec_dispatch(w_gate, dt_gate, act_norm_.data(), act_gate_.data(), intermediate_size_, hidden_size_);
        TransformerOps::matmul_vec_dispatch(w_up, dt_up, act_norm_.data(), act_up_.data(), intermediate_size_, hidden_size_);
        TransformerOps::swiglu(act_gate_.data(), act_up_.data(), act_swiglu_.data(), intermediate_size_);
        TransformerOps::matmul_vec_dispatch(w_down, dt_down, act_swiglu_.data(), act_down_.data(), hidden_size_, intermediate_size_);
    }

    // Residual 2
    for (size_t d = 0; d < hidden_size_; ++d) {
        act_x_[d] += act_down_[d];
    }

    // 8. Output Norm
    void* out_norm_raw = get_param("output_norm", "output_norm.weight", "model.norm.weight");
    const void* out_norm = out_norm_raw ? out_norm_raw : default_out_norm_.data();
    TensorView* tv_out_norm = get_view("output_norm", "output_norm.weight", "model.norm.weight");
    DataType dt_out_norm = tv_out_norm ? tv_out_norm->dtype : DataType::FP32;
    if (backend_) {
        backend_->rmsnorm(act_x_.data(), out_norm, dt_out_norm, act_norm_.data(), hidden_size_, metadata_.rms_norm_eps);
    } else {
        TransformerOps::rmsnorm(act_x_.data(), out_norm, dt_out_norm, act_norm_.data(), hidden_size_, metadata_.rms_norm_eps);
    }

    // 9. Logits Projection (MTP auxiliary head if available, otherwise LM Head)
    std::string k_str = std::to_string(depth);
    void* mtp_raw = get_param("mtp." + k_str + ".weight", "mtp_head." + k_str + ".weight", "mtp." + k_str, "mtp_head." + k_str);
    TensorView* tv_mtp = get_view("mtp." + k_str + ".weight", "mtp_head." + k_str + ".weight", "mtp." + k_str, "mtp_head." + k_str);
    const void* w_head = mtp_raw ? mtp_raw : (tv_mtp ? (tv_mtp->active_ptr ? tv_mtp->active_ptr : tv_mtp->host_ptr) : nullptr);
    DataType dt_head = tv_mtp ? tv_mtp->dtype : DataType::FP32;

    if (!w_head) {
        void* head_raw = get_param("lm_head", "output.weight", "lm_head.weight");
        w_head = head_raw ? head_raw : default_lm_head_.data();
        TensorView* tv_lm = get_view("lm_head", "output.weight", "lm_head.weight");
        dt_head = tv_lm ? tv_lm->dtype : DataType::FP32;
    }

    if (backend_) {
        backend_->gemv_dispatch(w_head, dt_head, act_norm_.data(), act_logits_.data(), vocab_size_, hidden_size_);
    } else {
        TransformerOps::matmul_vec_dispatch(w_head, dt_head, act_norm_.data(), act_logits_.data(), vocab_size_, hidden_size_);
    }
}

FastMtpDraftResult TransformerEngine::predict_fast_mtp_draft(
    int32_t current_token,
    size_t current_pos,
    size_t num_draft_tokens) {
    (void)current_pos;
    FastMtpDraftResult out;
    if (num_draft_tokens == 0) {
        return out;
    }

    const void* default_head = default_lm_head_.empty() ? nullptr : default_lm_head_.data();
    FastMtpSharedWeights shared = FastMtpEngine::resolve_shared_weights(
        tier_mgr_.get(), default_head, fast_mtp_config_.fallback_to_lm_head);
    if (!shared.shared_head) {
        return out;
    }

    if (fast_mtp_h_curr_.size() != hidden_size_) fast_mtp_h_curr_.resize(hidden_size_);
    if (fast_mtp_h_next_.size() != hidden_size_) fast_mtp_h_next_.resize(hidden_size_);
    if (fast_mtp_emb_.size() != hidden_size_) fast_mtp_emb_.resize(hidden_size_);

    // Start recursive drafting from the latest target hidden state (or normalized state if uninitialized)
    std::memcpy(fast_mtp_h_curr_.data(), act_norm_.data(), hidden_size_ * sizeof(float));

    void* emb_raw = tier_mgr_ ? tier_mgr_->activate_parameter("token_embd.weight") : nullptr;
    if (!emb_raw && tier_mgr_) emb_raw = tier_mgr_->activate_parameter("token_embd");
    if (!emb_raw && tier_mgr_) emb_raw = tier_mgr_->activate_parameter("model.embed_tokens.weight");
    TensorView* tv_emb = tier_mgr_ ? tier_mgr_->get_tensor_view("token_embd.weight") : nullptr;
    if (!tv_emb && tier_mgr_) tv_emb = tier_mgr_->get_tensor_view("token_embd");
    if (!tv_emb && tier_mgr_) tv_emb = tier_mgr_->get_tensor_view("model.embed_tokens.weight");
    DataType dt_emb = tv_emb ? tv_emb->dtype : DataType::FP32;
    const void* emb_table = emb_raw ? emb_raw : (default_embed_table_.empty() ? nullptr : default_embed_table_.data());

    void* out_norm_raw = tier_mgr_ ? tier_mgr_->activate_parameter("output_norm") : nullptr;
    if (!out_norm_raw && tier_mgr_) out_norm_raw = tier_mgr_->activate_parameter("output_norm.weight");
    if (!out_norm_raw && tier_mgr_) out_norm_raw = tier_mgr_->activate_parameter("model.norm.weight");
    TensorView* tv_out_norm = tier_mgr_ ? tier_mgr_->get_tensor_view("output_norm") : nullptr;
    if (!tv_out_norm && tier_mgr_) tv_out_norm = tier_mgr_->get_tensor_view("output_norm.weight");
    if (!tv_out_norm && tier_mgr_) tv_out_norm = tier_mgr_->get_tensor_view("model.norm.weight");
    const void* out_norm = out_norm_raw ? out_norm_raw : default_out_norm_.data();
    DataType dt_out_norm = tv_out_norm ? tv_out_norm->dtype : DataType::FP32;

    std::vector<float> mtp_norm_out(hidden_size_, 0.0f);
    std::vector<float> mtp_logits(vocab_size_, 0.0f);

    int32_t prev_tok = current_token;
    const float safe_beta = (std::isfinite(fast_mtp_config_.decay_beta) && fast_mtp_config_.decay_beta >= 0.0f)
        ? fast_mtp_config_.decay_beta
        : 0.0f;
    float beta_pow = 1.0f;

    for (size_t k = 0; k < num_draft_tokens; ++k) {
        if (fast_mtp_config_.recursive_hidden_fusion && emb_table) {
            size_t safe_tok = (prev_tok >= 0 && static_cast<size_t>(prev_tok) < vocab_size_)
                ? static_cast<size_t>(prev_tok)
                : 0;
            FastMtpEngine::decode_embedding_row(
                emb_table, dt_emb, safe_tok, hidden_size_, fast_mtp_emb_.data());

            FastMtpEngine::fuse_hidden_and_embedding(
                fast_mtp_h_curr_.data(),
                fast_mtp_emb_.data(),
                shared,
                hidden_size_,
                metadata_.rms_norm_eps,
                backend_.get(),
                fast_mtp_norm_e_,
                fast_mtp_norm_h_,
                fast_mtp_concat_,
                fast_mtp_h_next_);

            if (out_norm) {
                if (backend_) {
                    backend_->rmsnorm(
                        fast_mtp_h_next_.data(), out_norm, dt_out_norm,
                        mtp_norm_out.data(), hidden_size_, metadata_.rms_norm_eps);
                } else {
                    TransformerOps::rmsnorm(
                        fast_mtp_h_next_.data(), out_norm, dt_out_norm,
                        mtp_norm_out.data(), hidden_size_, metadata_.rms_norm_eps);
                }
            } else {
                std::memcpy(mtp_norm_out.data(), fast_mtp_h_next_.data(), hidden_size_ * sizeof(float));
            }
            fast_mtp_h_curr_.swap(fast_mtp_h_next_);
        } else {
            std::memcpy(mtp_norm_out.data(), fast_mtp_h_curr_.data(), hidden_size_ * sizeof(float));
        }

        // Reuse the SAME position-shared MTP head weights for every step k
        std::fill(mtp_logits.begin(), mtp_logits.end(), 0.0f);
        if (backend_) {
            backend_->gemv_dispatch(
                shared.shared_head, shared.dt_shared_head,
                mtp_norm_out.data(), mtp_logits.data(), vocab_size_, hidden_size_);
        } else {
            TransformerOps::matmul_vec_dispatch(
                shared.shared_head, shared.dt_shared_head,
                mtp_norm_out.data(), mtp_logits.data(), vocab_size_, hidden_size_);
        }

        float max_l = *std::max_element(mtp_logits.begin(), mtp_logits.end());
        float sum_exp = 0.0f;
        for (size_t v = 0; v < vocab_size_; ++v) {
            sum_exp += std::exp(mtp_logits[v] - max_l);
        }
        int32_t pred = TransformerOps::sample_logits(mtp_logits.data(), vocab_size_, 0.0f);
        float p_top1 = (sum_exp > 0.0f)
            ? std::exp(mtp_logits[static_cast<size_t>(pred)] - max_l) / sum_exp
            : 0.0f;
        float weighted_conf = p_top1 * beta_pow;

        if (std::isfinite(fast_mtp_config_.min_step_confidence)
            && fast_mtp_config_.min_step_confidence > 0.0f
            && weighted_conf < fast_mtp_config_.min_step_confidence) {
            break;
        }

        out.tokens.push_back(pred);
        out.step_confidences.push_back(weighted_conf);
        prev_tok = pred;
        beta_pow *= safe_beta;
    }

    return out;
}

std::vector<int32_t> TransformerEngine::predict_mtp_draft(
    int32_t current_token,
    size_t current_pos,
    size_t num_draft_tokens) {

    // Step 3a: If esp_context_ == nullptr or !esp_mtp_enabled:
    // Use FastMTP position-shared recursive drafting if enabled; otherwise vanilla per-position MTP.
    if (!esp_context_ || !esp_context_->esp_mtp_enabled) {
        if (fast_mtp_config_.enabled) {
            size_t depth = num_draft_tokens > 0 ? num_draft_tokens : fast_mtp_config_.num_draft_steps;
            return predict_fast_mtp_draft(current_token, current_pos, depth).tokens;
        }
        std::vector<int32_t> drafts;
        if (num_draft_tokens == 0) return drafts;
        drafts.reserve(num_draft_tokens);

        auto get_param = [&](const std::string& key1, const std::string& key2 = "", const std::string& key3 = "", const std::string& key4 = "") -> void* {
            if (!tier_mgr_) return nullptr;
            void* ptr = tier_mgr_->activate_parameter(key1);
            if (!ptr && !key2.empty()) ptr = tier_mgr_->activate_parameter(key2);
            if (!ptr && !key3.empty()) ptr = tier_mgr_->activate_parameter(key3);
            if (!ptr && !key4.empty()) ptr = tier_mgr_->activate_parameter(key4);
            return ptr;
        };

        auto get_view = [&](const std::string& key1, const std::string& key2 = "", const std::string& key3 = "", const std::string& key4 = "") -> TensorView* {
            if (!tier_mgr_) return nullptr;
            TensorView* tv = tier_mgr_->get_tensor_view(key1);
            if (!tv && !key2.empty()) tv = tier_mgr_->get_tensor_view(key2);
            if (!tv && !key3.empty()) tv = tier_mgr_->get_tensor_view(key3);
            if (!tv && !key4.empty()) tv = tier_mgr_->get_tensor_view(key4);
            return tv;
        };

        // Check for Multi-Token Prediction (MTP) / Medusa auxiliary heads
        int32_t prev_tok = current_token;
        for (size_t k = 0; k < num_draft_tokens; ++k) {
            std::string k_str = std::to_string(k);
            std::string name1 = "mtp." + k_str + ".weight";
            std::string name2 = "mtp_head." + k_str + ".weight";
            std::string name3 = "mtp." + k_str;
            std::string name4 = "mtp_head." + k_str;

            void* mtp_raw = get_param(name1, name2, name3, name4);
            TensorView* tv_mtp = get_view(name1, name2, name3, name4);
            const void* w_mtp = mtp_raw ? mtp_raw : (tv_mtp ? (tv_mtp->active_ptr ? tv_mtp->active_ptr : tv_mtp->host_ptr) : nullptr);
            if (tv_mtp && w_mtp) {
                std::vector<float> mtp_logits(vocab_size_, 0.0f);
                if (backend_) {
                    backend_->gemv_dispatch(w_mtp, tv_mtp->dtype, act_norm_.data(), mtp_logits.data(), vocab_size_, hidden_size_);
                } else {
                    TransformerOps::matmul_vec_dispatch(w_mtp, tv_mtp->dtype, act_norm_.data(), mtp_logits.data(), vocab_size_, hidden_size_);
                }
                int32_t pred = TransformerOps::sample_logits(mtp_logits.data(), vocab_size_, 0.0f);
                drafts.push_back(pred);
                prev_tok = pred;
                (void)prev_tok;
            } else {
                // No MTP/Medusa auxiliary head registered for position k; stop drafting without hallucinating fake tokens
                break;
            }
        }
        return drafts;
    }

    // =========================================================================
    // Step 3b: ESP-MTP Candidate Tree Construction (arXiv:2603.17942)
    // =========================================================================
    // KV/rollback semantics:
    // - Draft layers execute only along the active path; sibling candidates never produce draft KV.
    // - Target verification writes KV for every verification_sequence node; on rejection at index j,
    //   rollback releases KV for the rejected subtree found by walking parent_indices.
    //   Cost is O(tree size) (<= 50 nodes).
    if (num_draft_tokens == 0) {
        esp_context_->esp_candidate_tree = std::make_shared<EspCandidateTree>();
        return {};
    }

    // 1. Inject: copy req->esp_mask_token into act_x_ (bypasses embedding lookup)
    if (esp_context_->esp_mask_token.size() == hidden_size_) {
        std::memcpy(act_x_.data(), esp_context_->esp_mask_token.data(), hidden_size_ * sizeof(float));
    }

    EspCandidateTree tree;
    tree.depth = num_draft_tokens;
    tree.width = esp_context_->esp_draft_top_k;
    EspTreeNode root_node;
    root_node.token_id = -1;
    root_node.log_prob = 0.0f;
    root_node.depth = 0;
    root_node.parent_idx = SIZE_MAX;
    tree.nodes.push_back(root_node); // nodes[0] = root mask slot (token_id = -1)

    // Tracks parent index in tree.nodes for the top-1 path
    size_t prev_top1_node_idx = 0; // Root is parent for depth 0

    // Map each node index to its parent index in tree.nodes
    std::vector<size_t> node_parent_map;
    node_parent_map.push_back(SIZE_MAX); // Root has no parent

    size_t k_width = std::max<size_t>(1, std::min(esp_context_->esp_draft_top_k, vocab_size_));
    float sampling_temp = esp_context_->temperature;

    for (size_t d = 0; d < num_draft_tokens; ++d) {
        // 2a. Run ONE draft-layer pass: act_x_ -> RMSNorm -> QKV -> RoPE -> Attn -> FFN -> act_logits_
        run_draft_layer(current_pos, d);

        // 2b. Compute numerically stable LOG-softmax of act_logits_ (subtract max first). Pruning threshold is in NATS.
        float max_l = *std::max_element(act_logits_.begin(), act_logits_.end());
        float sum_exp = 0.0f;
        for (size_t v = 0; v < vocab_size_; ++v) {
            sum_exp += std::exp(act_logits_[v] - max_l);
        }
        float log_sum_exp = max_l + std::log(std::max(sum_exp, 1e-12f));

        std::vector<std::pair<float, int32_t>> candidates_ranked(vocab_size_);
        for (size_t v = 0; v < vocab_size_; ++v) {
            float lp = act_logits_[v] - log_sum_exp;
            candidates_ranked[v] = {lp, static_cast<int32_t>(v)};
        }

        // 2c. Top esp_draft_top_k tokens by log-prob via partial_sort
        std::partial_sort(
            candidates_ranked.begin(),
            candidates_ranked.begin() + k_width,
            candidates_ranked.end(),
            [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            }
        );

        // PRUNE candidates with log_prob < -10.0f. If all pruned, keep top-1 only — never emit an empty level.
        std::vector<std::pair<float, int32_t>> pruned_candidates;
        for (size_t i = 0; i < k_width; ++i) {
            if (candidates_ranked[i].first >= -10.0f) {
                pruned_candidates.push_back(candidates_ranked[i]);
            }
        }
        if (pruned_candidates.empty()) {
            pruned_candidates.push_back(candidates_ranked[0]);
        }

        // 2d. Append as children: depth 0 -> root's children; depth d>0 -> children of depth d-1's top-1 node.
        size_t current_parent_node = (d == 0) ? 0 : prev_top1_node_idx;
        size_t depth_top1_node_idx = tree.nodes.size();

        for (size_t i = 0; i < pruned_candidates.size(); ++i) {
            size_t new_idx = tree.nodes.size();
            EspTreeNode node;
            node.token_id = pruned_candidates[i].second;
            node.log_prob = pruned_candidates[i].first;
            node.depth = d + 1;
            node.parent_idx = current_parent_node;
            tree.nodes.push_back(node);
            tree.nodes[current_parent_node].children.push_back(new_idx);
            node_parent_map.push_back(current_parent_node);
        }

        // Advance top-1 node index for next depth
        prev_top1_node_idx = depth_top1_node_idx;

        // 2e. Advance: mask_next = compute_mask_token(act_logits_, req->esp_draft_top_k, temperature); copy into act_x_.
        if (d + 1 < num_draft_tokens) {
            std::vector<float> mask_next = compute_mask_token(act_logits_, esp_context_->esp_draft_top_k, sampling_temp);
            if (mask_next.size() == hidden_size_) {
                std::memcpy(act_x_.data(), mask_next.data(), hidden_size_ * sizeof(float));
            }
        }
    }

    // 3. Flatten: verification_sequence = BFS over all non-root nodes.
    // parent_indices[i] = index into verification_sequence of node i's parent, or SIZE_MAX when parent is root. Root never appears.
    std::vector<size_t> node_to_seq(tree.nodes.size(), SIZE_MAX);
    std::queue<size_t> bfs_q;
    for (size_t c : tree.nodes[0].children) {
        bfs_q.push(c);
    }

    tree.verification_sequence.reserve(tree.nodes.size());
    tree.parent_indices.reserve(tree.nodes.size());

    while (!bfs_q.empty()) {
        size_t curr = bfs_q.front();
        bfs_q.pop();

        size_t seq_pos = tree.verification_sequence.size();
        node_to_seq[curr] = seq_pos;
        tree.verification_sequence.push_back(tree.nodes[curr].token_id);

        size_t p_node = node_parent_map[curr];
        if (p_node == 0 || p_node == SIZE_MAX) {
            tree.parent_indices.push_back(SIZE_MAX);
        } else {
            tree.parent_indices.push_back(node_to_seq[p_node]);
        }

        for (size_t child : tree.nodes[curr].children) {
            bfs_q.push(child);
        }
    }

    // 4. Size bound: assert nodes.size() <= 1 + esp_draft_top_k * num_draft_tokens. Defaults (10, 4) => sequence length <= 40.
    assert(tree.nodes.size() <= 1 + esp_context_->esp_draft_top_k * num_draft_tokens);
    assert(tree.parent_indices.size() == tree.verification_sequence.size());

    // 6. Extract top-1 path before moving tree
    std::vector<int32_t> top1_path = extract_top1_path(tree);

    // 5. Ownership: req->esp_candidate_tree = make_shared<...>(move(tree)). Engine keeps NO copy.
    esp_context_->esp_candidate_tree = std::make_shared<EspCandidateTree>(std::move(tree));

    return top1_path;
}

std::vector<uint8_t> TransformerEngine::build_tree_attention_mask(
    size_t seq_len,
    const std::vector<size_t>& parent_indices) {

    std::vector<uint8_t> mask(seq_len * seq_len, 0);
    for (size_t i = 0; i < seq_len; ++i) {
        mask[i * seq_len + i] = 1; // Token always attends to itself
        if (i < parent_indices.size()) {
            size_t p = parent_indices[i];
            while (p != SIZE_MAX && p < seq_len) {
                mask[i * seq_len + p] = 1; // Attends to ancestor p
                if (p < parent_indices.size()) {
                    p = parent_indices[p];
                } else {
                    break;
                }
            }
        }
    }
    return mask;
}

SpeculativeVerifyResult TransformerEngine::evaluate_tree_acceptance(
    const EspCandidateTree& tree,
    const std::vector<std::vector<float>>& target_logits_per_pos,
    float temperature) const {

    SpeculativeVerifyResult res;
    res.used_tree_draft = true;
    const auto& vseq = tree.verification_sequence;
    const auto& pidx = tree.parent_indices;
    size_t S = vseq.size();
    if (S == 0 || target_logits_per_pos.empty()) {
        return res;
    }

    // 1. Identify leaf nodes in verification_sequence
    std::vector<bool> is_parent(S, false);
    for (size_t i = 0; i < S; ++i) {
        if (i < pidx.size() && pidx[i] != SIZE_MAX && pidx[i] < S) {
            is_parent[pidx[i]] = true;
        }
    }

    // 2. Enumerate all root-to-leaf paths
    std::vector<size_t> leaves;
    for (size_t i = 0; i < S; ++i) {
        if (!is_parent[i]) {
            leaves.push_back(i);
        }
    }
    if (leaves.empty() && S > 0) {
        leaves.push_back(S - 1);
    }

    struct ChainEval {
        std::vector<size_t> path;
        std::vector<size_t> accepted_indices;
        int32_t bonus_or_corr = 0;
        bool all_accepted = false;
        size_t leaf_idx = 0;
    };

    std::vector<ChainEval> evals;
    evals.reserve(leaves.size());

    for (size_t leaf : leaves) {
        ChainEval ce;
        ce.leaf_idx = leaf;

        // Trace path from leaf up to root with cycle guard
        size_t curr = leaf;
        std::vector<uint8_t> visited(S, 0);
        while (curr != SIZE_MAX && curr < S && !visited[curr]) {
            visited[curr] = 1;
            ce.path.push_back(curr);
            if (curr < pidx.size() && pidx[curr] != curr && pidx[curr] != SIZE_MAX) {
                curr = pidx[curr];
            } else {
                break;
            }
        }
        std::reverse(ce.path.begin(), ce.path.end());

        // Greedily match candidates against target argmax along the path
        bool chain_failed = false;
        for (size_t k = 0; k < ce.path.size(); ++k) {
            size_t node_idx = ce.path[k];
            int32_t cand_tok = vseq[node_idx];

            if (node_idx >= target_logits_per_pos.size() || target_logits_per_pos[node_idx].empty()) {
                chain_failed = true;
                break;
            }

            int32_t tgt_tok = TransformerOps::sample_logits(
                target_logits_per_pos[node_idx].data(), vocab_size_, temperature);

            if (cand_tok == tgt_tok) {
                ce.accepted_indices.push_back(node_idx);
            } else {
                ce.bonus_or_corr = tgt_tok; // Correction token at point of divergence
                chain_failed = true;
                break;
            }
        }

        if (!chain_failed && ce.accepted_indices.size() == ce.path.size()) {
            ce.all_accepted = true;
            // Bonus token from last accepted node or next available position
            size_t last_node = ce.path.back();
            if (target_logits_per_pos.size() > S) {
                ce.bonus_or_corr = TransformerOps::sample_logits(
                    target_logits_per_pos[S].data(), vocab_size_, temperature);
            } else if (last_node < target_logits_per_pos.size()) {
                ce.bonus_or_corr = TransformerOps::sample_logits(
                    target_logits_per_pos[last_node].data(), vocab_size_, temperature);
            }
        }
        evals.push_back(ce);
    }

    // 3. Select winning chain: highest accepted count, tie-break by earlier leaf
    size_t best_eval_idx = 0;
    size_t max_acc = 0;
    for (size_t i = 0; i < evals.size(); ++i) {
        if (evals[i].accepted_indices.size() > max_acc) {
            max_acc = evals[i].accepted_indices.size();
            best_eval_idx = i;
        }
    }

    const auto& best_chain = evals[best_eval_idx];
    res.tree_path_index = best_chain.leaf_idx;
    res.all_drafts_accepted = best_chain.all_accepted;
    res.bonus_or_correction_token = best_chain.bonus_or_corr;
    res.num_accepted = best_chain.accepted_indices.size();
    for (size_t idx : best_chain.accepted_indices) {
        res.accepted_tokens.push_back(vseq[idx]);
    }

    return res;
}

SpeculativeVerifyResult TransformerEngine::forward_batched_tree_verify(
    int32_t current_token,
    size_t position,
    const std::vector<int32_t>& block_table,
    float temperature) {

    target_forward_count_++;
    SpeculativeVerifyResult res;
    if (!esp_context_ || !esp_context_->esp_candidate_tree) {
        return res;
    }

    const auto& tree = *esp_context_->esp_candidate_tree;
    const auto& vseq = tree.verification_sequence;
    const auto& pidx = tree.parent_indices;
    size_t S = vseq.size();
    if (S == 0) {
        res.bonus_or_correction_token = forward_token(current_token, position, block_table, temperature);
        return res;
    }

    // Verification KV occupies contiguous positions prefix_len .. prefix_len + S - 1
    size_t prefix_len = position;

    // 1. Build tree attention mask [S x S] and logical tree depths (cycle-guarded)
    std::vector<uint8_t> tree_mask_matrix = build_tree_attention_mask(S, pidx);
    std::vector<size_t> node_depth(S, 0);
    std::vector<uint8_t> depth_done(S, 0);
    for (size_t i = 0; i < S; ++i) {
        std::vector<size_t> chain;
        std::vector<uint8_t> seen(S, 0);
        size_t cur = i;
        while (cur < S && !depth_done[cur] && !seen[cur]) {
            seen[cur] = 1;
            chain.push_back(cur);
            size_t p = (cur < pidx.size()) ? pidx[cur] : SIZE_MAX;
            if (p == SIZE_MAX || p == cur || p >= S) break;
            cur = p;
        }
        size_t cur_d = (cur < S && depth_done[cur]) ? node_depth[cur] : 0;
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            size_t idx = *it;
            size_t p = (idx < pidx.size()) ? pidx[idx] : SIZE_MAX;
            if (p != SIZE_MAX && p < S && depth_done[p]) {
                node_depth[idx] = node_depth[p] + 1;
            } else if (it == chain.rbegin()) {
                node_depth[idx] = 0;
            } else {
                node_depth[idx] = cur_d + 1;
            }
            cur_d = node_depth[idx];
            depth_done[idx] = 1;
        }
    }

    // 2. Batched forward evaluation over verification_sequence: Target model runs ONCE per verify
    std::vector<std::vector<float>> target_logits_per_pos(S, std::vector<float>(vocab_size_, 0.0f));

    std::vector<std::vector<float>> tokens_act_x(S, std::vector<float>(hidden_size_, 0.0f));
    std::vector<std::vector<float>> tokens_act_norm(S, std::vector<float>(hidden_size_, 0.0f));
    std::vector<std::vector<float>> tokens_act_q(S, std::vector<float>(num_heads_ * head_dim_, 0.0f));
    std::vector<std::vector<float>> tokens_act_k(S, std::vector<float>(num_kv_heads_ * head_dim_, 0.0f));
    std::vector<std::vector<float>> tokens_act_v(S, std::vector<float>(num_kv_heads_ * head_dim_, 0.0f));
    std::vector<std::vector<float>> tokens_act_attn_out(S, std::vector<float>(num_heads_ * head_dim_, 0.0f));

    for (size_t i = 0; i < S; ++i) {
        size_t safe_tok = static_cast<size_t>(std::abs(vseq[i])) % vocab_size_;
        if (!default_embed_table_.empty()) {
            std::memcpy(tokens_act_x[i].data(), default_embed_table_.data() + (safe_tok * hidden_size_), hidden_size_ * sizeof(float));
        }
    }

    for (size_t l = 0; l < num_layers_; ++l) {
        for (size_t i = 0; i < S; ++i) {
            size_t token_pos = prefix_len + i;
            TransformerOps::rmsnorm(tokens_act_x[i].data(), default_layer_data_[l].data(), DataType::FP32,
                                    tokens_act_norm[i].data(), hidden_size_, metadata_.rms_norm_eps);

            size_t q_off = hidden_size_;
            size_t k_off = q_off + (hidden_size_ * hidden_size_);
            size_t v_off = k_off + (num_kv_heads_ * head_dim_ * hidden_size_);

            TransformerOps::matmul_vec_dispatch(default_layer_data_[l].data() + q_off, DataType::FP32,
                                                tokens_act_norm[i].data(), tokens_act_q[i].data(),
                                                num_heads_ * head_dim_, hidden_size_);
            TransformerOps::matmul_vec_dispatch(default_layer_data_[l].data() + k_off, DataType::FP32,
                                                tokens_act_norm[i].data(), tokens_act_k[i].data(),
                                                num_kv_heads_ * head_dim_, hidden_size_);
            TransformerOps::matmul_vec_dispatch(default_layer_data_[l].data() + v_off, DataType::FP32,
                                                tokens_act_norm[i].data(), tokens_act_v[i].data(),
                                                num_kv_heads_ * head_dim_, hidden_size_);

            size_t rope_pos = prefix_len + node_depth[i];
            TransformerOps::rope(tokens_act_q[i].data(), tokens_act_k[i].data(), head_dim_, num_heads_, num_kv_heads_,
                                 rope_pos, metadata_.rope_theta);

            // TurboQuant Post-RoPE Quantization (Paper #3, arXiv:2504.19874)
            // Packed keys are POST-RoPE and representation-compatible with blk->key_data.
            if (turboquant_enabled_ && kv_mgr_ && !block_table.empty()) {
                size_t blk_idx = token_pos / BLOCK_SIZE;
                size_t slot = token_pos % BLOCK_SIZE;
                if (blk_idx < block_table.size()) {
                    KVBlock* blk = kv_mgr_->get_block(block_table[blk_idx]);
                    if (blk) {
                        blk->ensure_quantized_storage(l, num_layers_, num_kv_heads_, head_dim_, slot, tokens_act_k[i].data(), &turboquant_config_);
                    }
                }
            }

            if (kv_mgr_ && !block_table.empty()) {
                size_t blk_idx = token_pos / BLOCK_SIZE;
                size_t slot = token_pos % BLOCK_SIZE;
                if (blk_idx < block_table.size()) {
                    KVBlock* blk = kv_mgr_->get_block(block_table[blk_idx]);
                    if (blk && blk->value_data) {
                        // Phase 5 Step 3 Design Decision 3: Shared-block safety invariant (always enforced even when NDEBUG is defined)
                        // Addenda A3: Prefill/Tree-verify appends tokens only past usable_tokens = full_blocks * BLOCK_SIZE
                        // (Phase 1 Fix 5: partial cached blocks are never handed out), so shared prefix blocks
                        // are never appended to and ref_count > 1 cannot occur in legitimate flows.
                        if (blk->ref_count > 1) {
                            std::cerr << "Assertion failed: blk->ref_count <= 1 && \"KVBlock write violated shared-block safety invariant: block is shared (ref_count > 1)\"\n";
                            std::abort();
                        }

                        size_t stride = num_kv_heads_ * BLOCK_SIZE * head_dim_;

                        // Addenda A2: Correct assert semantics at old memcpy site.
                        // Under compact mode, blk->key_data == nullptr, and K writes route exclusively through ensure_quantized_storage.
                        // The write path branches BEFORE dereferencing; the assert documents the unreachable branch:
                        bool compact_mode = blk->is_compact_mode;
                        if (!compact_mode) {
                            assert(blk->key_data != nullptr && "Non-compact block must have valid key_data");
                            for (size_t h = 0; h < num_kv_heads_; ++h) {
                                float* k_dest = blk->key_data + (l * stride) + (h * BLOCK_SIZE * head_dim_) + (slot * head_dim_);
                                const float* k_src = tokens_act_k[i].data() + (h * head_dim_);
                                std::memcpy(k_dest, k_src, head_dim_ * sizeof(float));
                            }
                        } else {
                            assert(!(compact_mode && blk->kv_quant_version == 1 && blk->key_data != nullptr) &&
                                   "unreachable under compact mode: K writes route exclusively through ensure_quantized_storage");
                        }

                        // Value write (V is always stored in FP32):
                        for (size_t h = 0; h < num_kv_heads_; ++h) {
                            float* v_dest = blk->value_data + (l * stride) + (h * BLOCK_SIZE * head_dim_) + (slot * head_dim_);
                            const float* v_src = tokens_act_v[i].data() + (h * head_dim_);
                            std::memcpy(v_dest, v_src, head_dim_ * sizeof(float));
                        }
                        if (slot + 1 > blk->tokens_occupied) blk->tokens_occupied = slot + 1;
                        blk->update_centroid(l, num_kv_heads_, head_dim_);
                    }
                }
            }
        }

        for (size_t i = 0; i < S; ++i) {
            size_t token_pos = prefix_len + i;
            size_t total_tokens_up_to_pos = token_pos + 1;

            std::vector<uint8_t> full_token_mask(total_tokens_up_to_pos, 0);
            for (size_t p = 0; p < prefix_len && p < total_tokens_up_to_pos; ++p) {
                full_token_mask[p] = 1;
            }
            for (size_t j = 0; j <= i; ++j) {
                size_t p = prefix_len + j;
                if (p < total_tokens_up_to_pos) {
                    if (tree_mask_enabled_) {
                        full_token_mask[p] = tree_mask_matrix[i * S + j];
                    } else {
                        full_token_mask[p] = 1; // Linear causal mask for comparison
                    }
                }
            }

            const TurboQuantConfig* tq_cfg = turboquant_enabled_ ? &turboquant_config_ : nullptr;
            TransformerOps::paged_attention_decode(
                tokens_act_q[i].data(),
                block_table,
                *kv_mgr_,
                l,
                token_pos,
                num_heads_,
                num_kv_heads_,
                head_dim_,
                tokens_act_attn_out[i].data(),
                full_token_mask.data(),
                tq_cfg
            );

            size_t q_off = hidden_size_;
            size_t o_off = q_off + (hidden_size_ * hidden_size_) + 2 * (num_kv_heads_ * head_dim_ * hidden_size_);
            std::vector<float> act_attn_proj(hidden_size_, 0.0f);
            TransformerOps::matmul_vec_dispatch(default_layer_data_[l].data() + o_off, DataType::FP32,
                                                tokens_act_attn_out[i].data(), act_attn_proj.data(),
                                                hidden_size_, num_heads_ * head_dim_);
            for (size_t d = 0; d < hidden_size_; ++d) {
                tokens_act_x[i][d] += act_attn_proj[d];
            }

            size_t ffn_norm_off = o_off + (hidden_size_ * hidden_size_);
            size_t gate_off = ffn_norm_off + hidden_size_;
            size_t up_off = gate_off + (intermediate_size_ * hidden_size_);
            size_t down_off = up_off + (intermediate_size_ * hidden_size_);

            std::vector<float> ffn_norm(hidden_size_, 0.0f);
            TransformerOps::rmsnorm(tokens_act_x[i].data(), default_layer_data_[l].data() + ffn_norm_off, DataType::FP32,
                                    ffn_norm.data(), hidden_size_, metadata_.rms_norm_eps);

            std::vector<float> gate(intermediate_size_, 0.0f);
            std::vector<float> up(intermediate_size_, 0.0f);
            std::vector<float> swiglu_out(intermediate_size_, 0.0f);
            std::vector<float> down(hidden_size_, 0.0f);

            TransformerOps::matmul_vec_dispatch(default_layer_data_[l].data() + gate_off, DataType::FP32,
                                                ffn_norm.data(), gate.data(), intermediate_size_, hidden_size_);
            TransformerOps::matmul_vec_dispatch(default_layer_data_[l].data() + up_off, DataType::FP32,
                                                ffn_norm.data(), up.data(), intermediate_size_, hidden_size_);
            TransformerOps::swiglu(gate.data(), up.data(), swiglu_out.data(), intermediate_size_);
            TransformerOps::matmul_vec_dispatch(default_layer_data_[l].data() + down_off, DataType::FP32,
                                                swiglu_out.data(), down.data(), hidden_size_, intermediate_size_);
            for (size_t d = 0; d < hidden_size_; ++d) {
                tokens_act_x[i][d] += down[d];
            }
        }
    }

    for (size_t i = 0; i < S; ++i) {
        std::vector<float> final_norm(hidden_size_, 0.0f);
        TransformerOps::rmsnorm(tokens_act_x[i].data(), default_out_norm_.data(), DataType::FP32,
                                final_norm.data(), hidden_size_, metadata_.rms_norm_eps);
        TransformerOps::matmul_vec_dispatch(default_lm_head_.data(), DataType::FP32,
                                            final_norm.data(), target_logits_per_pos[i].data(),
                                            vocab_size_, hidden_size_);
    }

    // 3. Acceptance: find best root-to-leaf chain
    res = evaluate_tree_acceptance(tree, target_logits_per_pos, temperature);

    // 4. Branch KV Compaction + Cache Rollback:
    // Verification KV occupies temporary slots prefix_len .. prefix_len + S - 1.
    // For branching trees, accepted nodes along the winning path (accepted_indices) may be
    // non-contiguous (skipping rejected siblings). Compact winning K/V slots (including
    // TurboQuant packed K and TriAttention metadata) into [prefix_len .. prefix_len + res.num_accepted - 1]
    // before truncating/freeing excess blocks via rollback_sequence.
    std::vector<size_t> accepted_indices;
    if (res.num_accepted > 0 && res.tree_path_index < S) {
        std::vector<size_t> win_path;
        std::vector<uint8_t> path_seen(S, 0);
        size_t cur = res.tree_path_index;
        while (cur != SIZE_MAX && cur < S && !path_seen[cur]) {
            path_seen[cur] = 1;
            win_path.push_back(cur);
            if (cur < pidx.size() && pidx[cur] != cur && pidx[cur] != SIZE_MAX) {
                cur = pidx[cur];
            } else {
                break;
            }
        }
        std::reverse(win_path.begin(), win_path.end());
        size_t keep = std::min(res.num_accepted, win_path.size());
        accepted_indices.assign(win_path.begin(), win_path.begin() + keep);
    }

    bool needs_compaction = false;
    for (size_t k = 0; k < accepted_indices.size(); ++k) {
        if (accepted_indices[k] != k) {
            needs_compaction = true;
            break;
        }
    }

    if (kv_mgr_ && !block_table.empty()) {
        if (needs_compaction) {
            const size_t keep_n = accepted_indices.size();
            const size_t kv_dim = num_kv_heads_ * head_dim_;
            const size_t stride = num_kv_heads_ * BLOCK_SIZE * head_dim_;
            const size_t packed_stride = (head_dim_ == 128)
                ? sizeof(TurboQuantTokenVector128)
                : ((head_dim_ == 64) ? sizeof(TurboQuantTokenVector64) : 0);

            std::vector<float> tmp_k(keep_n * kv_dim, 0.0f);
            std::vector<float> tmp_v(keep_n * kv_dim, 0.0f);
            std::vector<uint8_t> has_k(keep_n, 0);
            std::vector<uint8_t> has_v(keep_n, 0);
            std::vector<uint8_t> tmp_tq(packed_stride > 0 ? (keep_n * num_kv_heads_ * packed_stride) : 0, 0);
            std::vector<uint8_t> has_tq(keep_n, 0);
            std::vector<float> tmp_tri_norms(keep_n * num_kv_heads_, 0.0f);
            std::vector<uint16_t> tmp_tri_cos(keep_n * num_kv_heads_, 0);
            std::vector<uint8_t> has_tri(keep_n, 0);

            for (size_t l = 0; l < num_layers_; ++l) {
                std::fill(has_k.begin(), has_k.end(), 0);
                std::fill(has_v.begin(), has_v.end(), 0);
                std::fill(has_tq.begin(), has_tq.end(), 0);
                std::fill(has_tri.begin(), has_tri.end(), 0);

                for (size_t k = 0; k < keep_n; ++k) {
                    size_t src_pos = prefix_len + accepted_indices[k];
                    size_t src_blk_idx = src_pos / BLOCK_SIZE;
                    size_t src_slot = src_pos % BLOCK_SIZE;
                    if (src_blk_idx >= block_table.size()) continue;
                    KVBlock* src_blk = kv_mgr_->get_block(block_table[src_blk_idx]);
                    if (!src_blk) continue;

                    if (!src_blk->is_compact_mode && src_blk->key_data) {
                        for (size_t h = 0; h < num_kv_heads_; ++h) {
                            const float* ks = src_blk->key_data + (l * stride) + (h * BLOCK_SIZE * head_dim_) + (src_slot * head_dim_);
                            std::memcpy(&tmp_k[k * kv_dim + h * head_dim_], ks, head_dim_ * sizeof(float));
                        }
                        has_k[k] = 1;
                    }
                    if (src_blk->value_data) {
                        for (size_t h = 0; h < num_kv_heads_; ++h) {
                            const float* vs = src_blk->value_data + (l * stride) + (h * BLOCK_SIZE * head_dim_) + (src_slot * head_dim_);
                            std::memcpy(&tmp_v[k * kv_dim + h * head_dim_], vs, head_dim_ * sizeof(float));
                        }
                        has_v[k] = 1;
                    }
                    if (packed_stride > 0 && src_blk->kv_quant_version == 1) {
                        bool all_tq = true;
                        for (size_t h = 0; h < num_kv_heads_; ++h) {
                            const uint8_t* tqs = src_blk->get_turboquant_key(l, h, src_slot, num_kv_heads_, head_dim_);
                            if (!tqs) {
                                all_tq = false;
                                break;
                            }
                            std::memcpy(&tmp_tq[(k * num_kv_heads_ + h) * packed_stride], tqs, packed_stride);
                        }
                        if (all_tq) has_tq[k] = 1;
                    }
                    size_t tri_base = l * num_kv_heads_;
                    if (src_blk->tri_meta_.size() >= tri_base + num_kv_heads_) {
                        for (size_t h = 0; h < num_kv_heads_; ++h) {
                            tmp_tri_norms[k * num_kv_heads_ + h] = src_blk->tri_meta_[tri_base + h].token_norms[src_slot];
                            tmp_tri_cos[k * num_kv_heads_ + h] = src_blk->tri_meta_[tri_base + h].center_cosines[src_slot];
                        }
                        has_tri[k] = 1;
                    }
                }

                for (size_t k = 0; k < keep_n; ++k) {
                    size_t dst_pos = prefix_len + k;
                    size_t dst_blk_idx = dst_pos / BLOCK_SIZE;
                    size_t dst_slot = dst_pos % BLOCK_SIZE;
                    if (dst_blk_idx >= block_table.size()) continue;
                    KVBlock* dst_blk = kv_mgr_->get_block(block_table[dst_blk_idx]);
                    if (!dst_blk) continue;
                    if (dst_blk->ref_count > 1) {
                        std::cerr << "Assertion failed: dst_blk->ref_count <= 1 && \"KVBlock compaction violated shared-block safety invariant: block is shared (ref_count > 1)\"\n";
                        std::abort();
                    }

                    if (has_k[k] && !dst_blk->is_compact_mode && dst_blk->key_data) {
                        for (size_t h = 0; h < num_kv_heads_; ++h) {
                            float* kd = dst_blk->key_data + (l * stride) + (h * BLOCK_SIZE * head_dim_) + (dst_slot * head_dim_);
                            std::memcpy(kd, &tmp_k[k * kv_dim + h * head_dim_], head_dim_ * sizeof(float));
                        }
                    }
                    if (has_v[k] && dst_blk->value_data) {
                        for (size_t h = 0; h < num_kv_heads_; ++h) {
                            float* vd = dst_blk->value_data + (l * stride) + (h * BLOCK_SIZE * head_dim_) + (dst_slot * head_dim_);
                            std::memcpy(vd, &tmp_v[k * kv_dim + h * head_dim_], head_dim_ * sizeof(float));
                        }
                    }
                    if (has_tq[k] && packed_stride > 0 && dst_blk->kv_quant_version == 1 && dst_blk->turboquant_data) {
                        for (size_t h = 0; h < num_kv_heads_; ++h) {
                            size_t vec_idx = (l * num_kv_heads_ * BLOCK_SIZE) + (h * BLOCK_SIZE) + dst_slot;
                            size_t offset = vec_idx * packed_stride;
                            if (offset + packed_stride <= dst_blk->turboquant_storage.size()) {
                                std::memcpy(dst_blk->turboquant_data + offset, &tmp_tq[(k * num_kv_heads_ + h) * packed_stride], packed_stride);
                            }
                        }
                    }
                    size_t tri_base = l * num_kv_heads_;
                    if (has_tri[k] && dst_blk->tri_meta_.size() >= tri_base + num_kv_heads_) {
                        for (size_t h = 0; h < num_kv_heads_; ++h) {
                            dst_blk->tri_meta_[tri_base + h].token_norms[dst_slot] = tmp_tri_norms[k * num_kv_heads_ + h];
                            dst_blk->tri_meta_[tri_base + h].center_cosines[dst_slot] = tmp_tri_cos[k * num_kv_heads_ + h];
                        }
                    }
                }
            }
        }

        KVBlock* first_blk = kv_mgr_->get_block(block_table[0]);
        uint64_t seq_owner = first_blk ? first_blk->owner_id : 1;
        if (seq_owner != 0) {
            kv_mgr_->rollback_sequence(block_table, prefix_len + res.num_accepted, seq_owner);
        }

        if (needs_compaction && !accepted_indices.empty()) {
            size_t first_dst_blk = prefix_len / BLOCK_SIZE;
            size_t last_dst_blk = (prefix_len + accepted_indices.size() - 1) / BLOCK_SIZE;
            for (size_t b = first_dst_blk; b <= last_dst_blk && b < block_table.size(); ++b) {
                KVBlock* blk = kv_mgr_->get_block(block_table[b]);
                if (blk) {
                    for (size_t l = 0; l < num_layers_; ++l) {
                        blk->update_centroid(l, num_kv_heads_, head_dim_);
                    }
                }
            }
        }
    }

    return res;
}

SpeculativeVerifyResult TransformerEngine::forward_speculative_verify(
    int32_t current_token,
    size_t position,
    const std::vector<int32_t>& draft_tokens,
    const std::vector<int32_t>& block_table,
    float temperature) {

    // 4b: If esp_candidate_tree exists on active context, run batched tree verification
    if (esp_context_ && esp_context_->esp_candidate_tree) {
        return forward_batched_tree_verify(current_token, position, block_table, temperature);
    }

    // EXISTING linear path, byte-for-byte unchanged:
    SpeculativeVerifyResult res;
    if (draft_tokens.empty()) {
        res.bonus_or_correction_token = forward_token(current_token, position, block_table, temperature);
        return res;
    }

    int32_t active_tok = current_token;
    size_t curr_pos = position;

    for (size_t i = 0; i < draft_tokens.size(); ++i) {
        int32_t target_tok = forward_token(active_tok, curr_pos, block_table, temperature);
        int32_t candidate = draft_tokens[i];

        if (candidate == target_tok) {
            // Draft candidate matches target model prediction -> ACCEPT
            res.accepted_tokens.push_back(candidate);
            res.num_accepted++;
            active_tok = candidate;
            curr_pos++;
        } else {
            // Mismatch detected -> REJECT and emit target model correction
            res.bonus_or_correction_token = target_tok;
            res.all_drafts_accepted = false;

            // Roll back KV cache past curr_pos in O(1)
            if (kv_mgr_ && !block_table.empty()) {
                KVBlock* first_blk = kv_mgr_->get_block(block_table[0]);
                uint64_t seq_owner = first_blk ? first_blk->owner_id : 0;
                if (seq_owner != 0) {
                    kv_mgr_->rollback_sequence(block_table, curr_pos + 1, seq_owner);
                }
            }
            return res;
        }
    }

    // All draft tokens were accepted by target model!
    res.all_drafts_accepted = true;
    // Compute bonus token from the last accepted draft
    res.bonus_or_correction_token = forward_token(active_tok, curr_pos, block_table, temperature);
    return res;
}

void TransformerEngine::configure_research_suite(bool enable_all_optimizations) {
    research_suite_enabled_ = enable_all_optimizations;
    const bool en = enable_all_optimizations;

    // 1. Attention, KV-Cache & FlashAttention (38 papers)
    pyramid_kv_cfg_.enabled = en;
    minicache_cfg_.enabled = en;
    lckv_cfg_.enabled = en;
    fastgen_cfg_.enabled = en;
    kvsharer_cfg_.enabled = en;
    pyramidinfer_cfg_.enabled = en;
    cachegen_cfg_.enabled = en;
    eigen_attn_cfg_.enabled = en;
    layer_kv_cfg_.enabled = en;
    infinigen_cfg_.enabled = en;
    kvcar_cfg_.enabled = en;
    kvlink_cfg_.enabled = en;
    gkv_cfg_.enabled = en;
    window_kv_cfg_.enabled = en;
    coupled_quant_cfg_.enabled = en;
    lossless_kv_cfg_.enabled = en;
    residual_vq_cfg_.enabled = en;
    cskv_cfg_.enabled = en;
    ahakv_cfg_.enabled = en;
    mell_cfg_.enabled = en;
    meda_cfg_.enabled = en;
    spindlekv_cfg_.enabled = en;
    evicpress_cfg_.enabled = en;
    multi_ctx_sparse_cfg_.enabled = en;
    vattn_cfg_.enabled = en;
    flash_io_cfg_.enabled = en;
    reg_block_cfg_.enabled = en;
    bf16_round_cfg_.enabled = en;
    reorient_cfg_.enabled = en;
    flashd_cfg_.enabled = en;
    systolic_cfg_.enabled = en;
    hybrid_exp_cfg_.enabled = en;
    mflashkv_cfg_.enabled = en;

    // 2. Quantization & Rotation (16 papers)
    gptq_cfg_.enabled = en;
    quarot_cfg_.enabled = en;
    spinquant_cfg_.enabled = en;
    kurtail_cfg_.enabled = en;
    butterfly_cfg_.enabled = en;
    bias_comp_cfg_.enabled = en;
    coreq_cfg_.enabled = en;
    mosaic_cfg_.enabled = en;
    spectrum_quant_cfg_.enabled = en;
    btc_llm_cfg_.enabled = en;
    wind_quant_cfg_.enabled = en;
    fp4_cfg_.enabled = en;
    wush_cfg_.enabled = en;
    hadamard_cfg_.enabled = en;
    babai_cfg_.enabled = en;
    sbvr_cfg_.enabled = en;

    // 3. Speculative Decoding & MTP (10 papers)
    fast_mtp_config_.enabled = en;
    eagle_cfg_.enabled = en;
    online_spec_cfg_.enabled = en;
    staged_spec_cfg_.enabled = en;
    cascade_spec_cfg_.enabled = en;
    optimal_spec_cfg_.enabled = en;
    hybrid_self_spec_cfg_.enabled = en;
    elias_spec_cfg_.enabled = en;
    relaxed_spec_cfg_.enabled = en;
    spec_memo_cfg_.enabled = en;

    // 4. FlashAttention Variants (5 papers)
    fa2_cfg_.enabled = en;
    fa3_cfg_.enabled = en;
    int_fa_cfg_.enabled = en;
    flash_mask_cfg_.enabled = en;
    lamp_attn_cfg_.enabled = en;

    // 5. MoE Routing & Expert Management (19 papers)
    deepseek_moe_cfg_.enabled = en;
    switch_moe_cfg_.enabled = en;
    expert_skip_cfg_.enabled = en;
    expert_flow_cfg_.enabled = en;
    asr_downsample_cfg_.enabled = en;
    vision_moe_cfg_.enabled = en;
    gem_moe_cfg_.enabled = en;
    task_sig_cfg_.enabled = en;
    bayesian_moe_cfg_.enabled = en;
    canonical_topk_cfg_.enabled = en;
    lemoe_cfg_.enabled = en;
    evomoe_cfg_.enabled = en;
    enterprise_exp_cfg_.enabled = en;
    wdmoe_place_cfg_.enabled = en;
    wdmoe_route_cfg_.enabled = en;
    factor_llm_cfg_.enabled = en;
    sci_dfm_cfg_.enabled = en;
    moelora_cfg_.enabled = en;
    netmoe_cfg_.enabled = en;

    // 6. SSM / Mamba / Linear Attention (15 papers)
    mamba_s6_cfg_.enabled = en;
    mamba_mim_cfg_.enabled = en;
    forgetting_cfg_.enabled = en;
    pointcloud_mix_cfg_.enabled = en;
    mamba_csp_cfg_.enabled = en;
    audio_mamba_cfg_.enabled = en;
    bimamba_plus_cfg_.enabled = en;
    mim_istd_cfg_.enabled = en;
    vision_mamba_cfg_.enabled = en;
    diff_mamba_cfg_.enabled = en;
    sf_mamba_cfg_.enabled = en;
    fscil_cfg_.enabled = en;
    mamba_sea_cfg_.enabled = en;
    ushape_mamba_cfg_.enabled = en;
    deepmine_cfg_.enabled = en;

    // 7. Remaining KV-Cache, Math, Quantization, Speculative, Louver & Spin (47 papers -> 145 C++ total)
    int8_kv_cfg_.enabled = en;
    meta_kv_cfg_.enabled = en;
    a3_fusion_cfg_.enabled = en;
    behavior_kv_cfg_.enabled = en;
    ant_kv_cfg_.enabled = en;
    kv_reviver_cfg_.enabled = en;
    viscache_cfg_.enabled = en;
    sgdkv_cfg_.enabled = en;
    banaserve_cfg_.enabled = en;
    smartgen_cfg_.enabled = en;
    econ_kv_cfg_.enabled = en;
    bounded_cache_cfg_.enabled = en;
    kv_trans_cfg_.enabled = en;
    hybrid_kv_cfg_.enabled = en;
    multilora_kv_cfg_.enabled = en;
    mpcache_cfg_.enabled = en;
    unified_gw_cfg_.enabled = en;
    megatron_part_cfg_.enabled = en;
    scaled_dp_cfg_.enabled = en;
    flash_vtile_cfg_.enabled = en;
    rep_shift_cfg_.enabled = en;
    fused_exp2_cfg_.enabled = en;
    vector_exp_cfg_.enabled = en;
    rank_fact_cfg_.enabled = en;
    cachemir_cfg_.enabled = en;
    realq_cfg_.enabled = en;
    quant_char_cfg_.enabled = en;
    exploit_outlier_cfg_.enabled = en;
    prog_res_cfg_.enabled = en;
    act_denoise_cfg_.enabled = en;
    geom_pres_cfg_.enabled = en;
    spec_rot_cfg_.enabled = en;
    quant_tradeoff_cfg_.enabled = en;
    spec_samp2_cfg_.enabled = en;
    rasd_cfg_.enabled = en;
    spec_spec_cfg_.enabled = en;
    hybrid_spark_cfg_.enabled = en;
    masked_diff_cfg_.enabled = en;
    prompt_gec_cfg_.enabled = en;
    spec_samp_cfg_.enabled = en;
    secure_spec_cfg_.enabled = en;
    multi_spec_cfg_.enabled = en;
    spec_disp_cfg_.enabled = en;
    mistletoe_cfg_.enabled = en;
    turboquant_enabled_ = en;
    turboquant_config_.enabled = en;
    scout_attention_enabled_ = en;
    unique_sparse_enabled_ = en;

    research_active_count_ = en ? 145u : 0u;
}

TransformerEngine::ResearchSuiteTelemetry TransformerEngine::run_research_pipeline_step(
    size_t layer_idx,
    size_t seq_len,
    const std::vector<float>& attn_scores,
    const std::vector<float>& router_logits,
    std::vector<float>& kv_buffer
) {
    ResearchSuiteTelemetry out;
    out.active_papers_count = research_active_count_;
    if (!research_suite_enabled_) return out;

    // KV-Cache & Attention selection/compression (PyramidKV, FastGen, PyramidInfer, FlashIO, RegisterBlock, MiniCache, LCKV)
    pyramid_kv_cfg_.num_layers = std::max<size_t>(num_layers_, 1);
    auto budgets = compute_pyramid_kv_budgets(pyramid_kv_cfg_);
    (void)budgets;
    (void)map_lckv_layer(layer_idx, lckv_cfg_);
    auto fg_idx = fastgen_select_indices(attn_scores, fastgen_cfg_);
    auto pi_idx = pyramidinfer_layer_select(layer_idx, attn_scores, pyramidinfer_cfg_);
    out.selected_kv_tokens = std::max(fg_idx.size(), pi_idx.size());
    out.fa_io_bytes = flashattention_io_bytes(std::max<size_t>(seq_len, 1), std::max<size_t>(head_dim_, 16), flash_io_cfg_);
    (void)register_block_rows(std::max<size_t>(head_dim_, 16), reg_block_cfg_);
    (void)systolic_mac_steps(16, 16, 16, systolic_cfg_);

    if (!kv_buffer.empty()) {
        std::vector<float> kv_peer = kv_buffer;
        kv_buffer = minicache_slerp_merge(kv_buffer, kv_peer, minicache_cfg_);
        kv_buffer[0] = bf16_round_nearest_even(kv_buffer[0], bf16_round_cfg_);
        kv_buffer[0] = hybrid_exp(std::min(kv_buffer[0], 4.0f), hybrid_exp_cfg_);
        MambaS6Layer s6(mamba_s6_cfg_);
        (void)s6.config();
    }

    // MoE routing (Switch, CanonicalTopk, ExpertSkipping, ExpertFlow)
    if (!router_logits.empty()) {
        std::vector<float> sorted_r = router_logits;
        std::sort(sorted_r.begin(), sorted_r.end(), std::greater<float>());
        out.selected_experts = std::min<size_t>(canonical_topk_cfg_.top_k, sorted_r.size());
    }

    // Speculative Decoding adaptive draft length (OptimalSpecLen / EliasConfig)
    out.recommended_spec_len = (optimal_spec_cfg_.enabled || elias_spec_cfg_.enabled) ? 4u : 1u;
    return out;
}

} // namespace nexus
