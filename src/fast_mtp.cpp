#include "fast_mtp.hpp"
#include "transformer_ops.hpp"
#include "quantization.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace nexus {

namespace {

std::pair<const void*, DataType> lookup_tensor_with_aliases(
    MemoryTierManager* tier_mgr,
    const std::vector<std::string>& keys) {
    if (!tier_mgr) {
        return {nullptr, DataType::FP32};
    }
    for (const auto& k : keys) {
        void* active = tier_mgr->activate_parameter(k);
        TensorView* tv = tier_mgr->get_tensor_view(k);
        if (active) {
            return {active, tv ? tv->dtype : DataType::FP32};
        }
        if (tv && (tv->active_ptr || tv->host_ptr)) {
            return {tv->active_ptr ? tv->active_ptr : tv->host_ptr, tv->dtype};
        }
    }
    return {nullptr, DataType::FP32};
}

} // namespace

FastMtpSharedWeights FastMtpEngine::resolve_shared_weights(
    MemoryTierManager* tier_mgr,
    const void* default_lm_head,
    bool fallback_to_lm_head) {
    FastMtpSharedWeights w;

    auto [enorm_ptr, enorm_dt] = lookup_tensor_with_aliases(tier_mgr, {
        "mtp.enorm.weight", "mtp.0.enorm.weight", "model.mtp.enorm.weight", "mtp.enorm"
    });
    w.enorm = enorm_ptr;
    w.dt_enorm = enorm_dt;

    auto [hnorm_ptr, hnorm_dt] = lookup_tensor_with_aliases(tier_mgr, {
        "mtp.hnorm.weight", "mtp.0.hnorm.weight", "model.mtp.hnorm.weight", "mtp.hnorm"
    });
    w.hnorm = hnorm_ptr;
    w.dt_hnorm = hnorm_dt;

    auto [eh_ptr, eh_dt] = lookup_tensor_with_aliases(tier_mgr, {
        "mtp.eh_proj.weight", "mtp.0.eh_proj.weight", "model.mtp.eh_proj.weight", "mtp.eh_proj"
    });
    w.eh_proj = eh_ptr;
    w.dt_eh_proj = eh_dt;

    // Position-shared MTP head resolution (explicit shared names first, then mtp.0 / mtp_head.0, then verifier lm_head)
    auto [head_ptr, head_dt] = lookup_tensor_with_aliases(tier_mgr, {
        "mtp.weight",
        "mtp_head.weight",
        "mtp.shared_head.head.weight",
        "model.mtp.shared_head.head.weight",
        "mtp.0.weight",
        "mtp_head.0.weight",
        "mtp.0",
        "mtp_head.0"
    });
    w.shared_head = head_ptr;
    w.dt_shared_head = head_dt;

    if (!w.shared_head && fallback_to_lm_head) {
        auto [lm_ptr, lm_dt] = lookup_tensor_with_aliases(tier_mgr, {
            "lm_head", "output.weight", "lm_head.weight"
        });
        if (lm_ptr) {
            w.shared_head = lm_ptr;
            w.dt_shared_head = lm_dt;
        } else {
            w.shared_head = default_lm_head;
            w.dt_shared_head = DataType::FP32;
        }
    }

    return w;
}

void FastMtpEngine::decode_embedding_row(
    const void* emb_table,
    DataType dtype,
    size_t token_idx,
    size_t hidden_size,
    float* out) {
    if (!emb_table || !out || hidden_size == 0) {
        return;
    }
    if (dtype == DataType::FP32) {
        const float* emb_row = static_cast<const float*>(emb_table) + (token_idx * hidden_size);
        std::memcpy(out, emb_row, hidden_size * sizeof(float));
    } else if (dtype == DataType::FP16) {
        const uint16_t* emb_row = static_cast<const uint16_t*>(emb_table) + (token_idx * hidden_size);
        for (size_t i = 0; i < hidden_size; ++i) {
            out[i] = QuantizationKernel::fp16_to_fp32(emb_row[i]);
        }
    } else if (dtype == DataType::GGUF_Q4_0) {
        size_t blocks_per_row = hidden_size / 32;
        const BlockQ4_0* blocks = static_cast<const BlockQ4_0*>(emb_table) + (token_idx * blocks_per_row);
        QuantizationKernel::dequantize_gguf_q4_0(blocks, out, blocks_per_row);
    } else if (dtype == DataType::GGUF_Q8_0) {
        size_t blocks_per_row = hidden_size / 32;
        const BlockQ8_0* blocks = static_cast<const BlockQ8_0*>(emb_table) + (token_idx * blocks_per_row);
        QuantizationKernel::dequantize_row_q8_0(blocks, out, hidden_size);
    } else if (dtype == DataType::GGUF_Q5_K) {
        size_t blocks_per_row = hidden_size / QK_K;
        const BlockQ5_K* blocks = static_cast<const BlockQ5_K*>(emb_table) + (token_idx * blocks_per_row);
        QuantizationKernel::dequantize_gguf_q5_k(blocks, out, blocks_per_row);
    } else if (dtype == DataType::GGUF_Q6_K) {
        size_t blocks_per_row = hidden_size / QK_K;
        const BlockQ6_K* blocks = static_cast<const BlockQ6_K*>(emb_table) + (token_idx * blocks_per_row);
        QuantizationKernel::dequantize_gguf_q6_k(blocks, out, blocks_per_row);
    } else {
        const float* emb_row = static_cast<const float*>(emb_table) + (token_idx * hidden_size);
        std::memcpy(out, emb_row, hidden_size * sizeof(float));
    }
}

void FastMtpEngine::fuse_hidden_and_embedding(
    const float* prev_hidden,
    const float* tok_embedding,
    const FastMtpSharedWeights& weights,
    size_t hidden_size,
    float rms_norm_eps,
    INexusComputeBackend* backend,
    std::vector<float>& scratch_norm_e,
    std::vector<float>& scratch_norm_h,
    std::vector<float>& scratch_concat,
    std::vector<float>& h_out) {
    if (hidden_size == 0 || !prev_hidden || !tok_embedding) {
        return;
    }

    if (scratch_norm_e.size() < hidden_size) scratch_norm_e.resize(hidden_size);
    if (scratch_norm_h.size() < hidden_size) scratch_norm_h.resize(hidden_size);
    if (h_out.size() < hidden_size) h_out.resize(hidden_size);

    // Apply RMSNorm to embedding and previous hidden state (using identity unit weights if none registered)
    auto apply_rmsnorm_or_unit = [&](const float* src, const void* w_ptr, DataType dt, float* dst) {
        if (w_ptr) {
            if (backend) {
                backend->rmsnorm(src, w_ptr, dt, dst, hidden_size, rms_norm_eps);
            } else {
                TransformerOps::rmsnorm(src, w_ptr, dt, dst, hidden_size, rms_norm_eps);
            }
        } else {
            float ss = 0.0f;
            for (size_t d = 0; d < hidden_size; ++d) {
                ss += src[d] * src[d];
            }
            float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(hidden_size) + rms_norm_eps);
            for (size_t d = 0; d < hidden_size; ++d) {
                dst[d] = src[d] * inv_rms;
            }
        }
    };

    apply_rmsnorm_or_unit(tok_embedding, weights.enorm, weights.dt_enorm, scratch_norm_e.data());
    apply_rmsnorm_or_unit(prev_hidden, weights.hnorm, weights.dt_hnorm, scratch_norm_h.data());

    if (weights.eh_proj) {
        // Concatenate [norm(e_{t+k}); norm(h_{t+k-1})] -> [2 * hidden_size] and project [H, 2H] -> [H]
        if (scratch_concat.size() < 2 * hidden_size) {
            scratch_concat.resize(2 * hidden_size);
        }
        std::memcpy(scratch_concat.data(), scratch_norm_e.data(), hidden_size * sizeof(float));
        std::memcpy(scratch_concat.data() + hidden_size, scratch_norm_h.data(), hidden_size * sizeof(float));
        if (backend) {
            backend->gemv_dispatch(
                weights.eh_proj, weights.dt_eh_proj,
                scratch_concat.data(), h_out.data(),
                hidden_size, 2 * hidden_size);
        } else {
            TransformerOps::matmul_vec_dispatch(
                weights.eh_proj, weights.dt_eh_proj,
                scratch_concat.data(), h_out.data(),
                hidden_size, 2 * hidden_size);
        }
    } else {
        // Residual recursive fusion when dedicated eh_proj is absent
        for (size_t d = 0; d < hidden_size; ++d) {
            h_out[d] = 0.5f * (scratch_norm_h[d] + scratch_norm_e[d]);
        }
    }
}

float FastMtpEngine::compute_decay_weighted_loss(
    const std::vector<float>& step_losses,
    float decay_beta) {
    float total = 0.0f;
    float weight = 1.0f;
    for (float loss : step_losses) {
        total += weight * loss;
        weight *= decay_beta;
    }
    return total;
}

} // namespace nexus
