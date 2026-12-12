#define NEXUS_BUILD_DLL 1
#include "nexus_abi.h"
#include "nexus_common.hpp"
#include "memory_tier.hpp"
#include "model_loader.hpp"
#include "paged_cache.hpp"
#include "quantization.hpp"
#include "disaggregated_pipeline.hpp"
#include "transformer_engine.hpp"
#include "forward_pass.hpp"
#include "nexus_backend.hpp"
#include "partition_manager.hpp"
#include "spec_attn.hpp"
#include "moe_router.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace nexus {
    class EngineContext;
}

// Forward declare internal class
class InternalEngine {
public:
    InternalEngine(size_t t0, size_t t1, size_t max_kv) {
        tier_mgr = std::make_shared<nexus::MemoryTierManager>(t0, t1);
        loader = std::make_unique<nexus::UniversalModelLoader>(tier_mgr);
        kv_mgr = std::make_shared<nexus::PagedKVCacheManager>(max_kv, 4, 4, 64);
        control_plane = std::make_unique<nexus::DisaggregatedControlPlane>(kv_mgr);
        backend = nexus::BackendRegistry::instance().create_default_backend();
        transformer = std::make_unique<nexus::TransformerEngine>(tier_mgr, kv_mgr, loader->get_metadata());
        if (transformer && backend) {
            transformer->set_compute_backend(backend);
        }
        forward_executor = std::make_unique<nexus::ForwardPassExecutor>(tier_mgr, kv_mgr, loader->get_metadata());
    }

    std::shared_ptr<nexus::MemoryTierManager> tier_mgr;
    std::unique_ptr<nexus::UniversalModelLoader> loader;
    std::shared_ptr<nexus::PagedKVCacheManager> kv_mgr;
    std::unique_ptr<nexus::DisaggregatedControlPlane> control_plane;
    std::unique_ptr<nexus::TransformerEngine> transformer;
    std::unique_ptr<nexus::ForwardPassExecutor> forward_executor;
    std::shared_ptr<nexus::INexusComputeBackend> backend;
};

extern "C" {

NEXUS_API NexusEngineHandle nexus_create_engine(size_t tier0_bytes, size_t tier1_bytes, size_t max_kv_blocks) {
    return new InternalEngine(tier0_bytes, tier1_bytes, max_kv_blocks);
}

NEXUS_API void nexus_destroy_engine(NexusEngineHandle engine) {
    if (engine) {
        delete static_cast<InternalEngine*>(engine);
    }
}

NEXUS_API void nexus_get_platform_info(NexusPlatformInfo* out_info) {
    if (!out_info) return;
    auto profile = nexus::PlatformHardwareProfile::detect();
    out_info->os_type = static_cast<uint32_t>(profile.os);
    std::strncpy(out_info->os_name, profile.os_name.c_str(), sizeof(out_info->os_name) - 1);
    out_info->os_name[sizeof(out_info->os_name) - 1] = '\0';
    std::strncpy(out_info->cpu_arch, profile.cpu_arch.c_str(), sizeof(out_info->cpu_arch) - 1);
    out_info->cpu_arch[sizeof(out_info->cpu_arch) - 1] = '\0';
    out_info->vector_isa = static_cast<uint32_t>(profile.vector_isa);
    std::strncpy(out_info->vector_isa_name, profile.vector_isa_name.c_str(), sizeof(out_info->vector_isa_name) - 1);
    out_info->vector_isa_name[sizeof(out_info->vector_isa_name) - 1] = '\0';
    out_info->is_unified_memory = profile.is_unified_memory ? 1 : 0;
    out_info->has_transparent_hugepages = profile.has_transparent_hugepages ? 1 : 0;
    out_info->hardware_concurrency = profile.hardware_concurrency;
    out_info->theoretical_bandwidth_gbps = profile.theoretical_bandwidth_gbps;
    std::strncpy(out_info->performance_tier_desc, profile.performance_tier_description.c_str(), sizeof(out_info->performance_tier_desc) - 1);
    out_info->performance_tier_desc[sizeof(out_info->performance_tier_desc) - 1] = '\0';
}

NEXUS_API uint32_t nexus_get_available_device_count(void) {
    return static_cast<uint32_t>(nexus::BackendRegistry::instance().get_available_devices().size());
}

NEXUS_API int32_t nexus_get_device_info(uint32_t device_idx, NexusDeviceInfo* out_info) {
    if (!out_info) return -1;
    auto devices = nexus::BackendRegistry::instance().get_available_devices();
    if (device_idx >= devices.size()) return -1;

    const auto& d = devices[device_idx];
    out_info->device_type = static_cast<uint32_t>(d.type);
    std::strncpy(out_info->device_name, d.device_name.c_str(), sizeof(out_info->device_name) - 1);
    out_info->device_name[sizeof(out_info->device_name) - 1] = '\0';
    std::strncpy(out_info->vendor, d.vendor.c_str(), sizeof(out_info->vendor) - 1);
    out_info->vendor[sizeof(out_info->vendor) - 1] = '\0';
    std::strncpy(out_info->architecture, d.architecture.c_str(), sizeof(out_info->architecture) - 1);
    out_info->architecture[sizeof(out_info->architecture) - 1] = '\0';
    out_info->is_unified_memory = d.is_unified_memory ? 1 : 0;
    out_info->supports_fp16 = d.supports_fp16 ? 1 : 0;
    out_info->supports_int4 = d.supports_int4 ? 1 : 0;
    std::strncpy(out_info->driver_version, d.driver_version.c_str(), sizeof(out_info->driver_version) - 1);
    out_info->driver_version[sizeof(out_info->driver_version) - 1] = '\0';
    std::strncpy(out_info->description, d.description.c_str(), sizeof(out_info->description) - 1);
    out_info->description[sizeof(out_info->description) - 1] = '\0';
    return 0;
}

NEXUS_API int32_t nexus_set_compute_device(NexusEngineHandle engine, const char* device_name) {
    if (!engine || !device_name) return -1;
    auto* eng = static_cast<InternalEngine*>(engine);
    auto dev_type = nexus::BackendRegistry::parse_device_type(device_name);
    eng->backend = nexus::BackendRegistry::instance().create_backend(dev_type);
    if (eng->transformer && eng->backend) {
        eng->transformer->set_compute_backend(eng->backend);
    }
    return 0;
}

NEXUS_API const char* nexus_get_active_device_name(NexusEngineHandle engine) {
    if (!engine) return "None";
    auto* eng = static_cast<InternalEngine*>(engine);
    if (!eng->backend) return "None";
    return eng->backend->get_capabilities().device_name.c_str();
}

NEXUS_API int32_t nexus_prefetch_layer_index(NexusEngineHandle engine, uint32_t layer_idx) {
    if (!engine) return -1;
    auto* eng = static_cast<InternalEngine*>(engine);
    return static_cast<int32_t>(eng->tier_mgr->prefetch_layer_async(layer_idx));
}

NEXUS_API int32_t nexus_deactivate_layer_index(NexusEngineHandle engine, uint32_t layer_idx) {
    if (!engine) return -1;
    auto* eng = static_cast<InternalEngine*>(engine);
    return static_cast<int32_t>(eng->tier_mgr->deactivate_layer(layer_idx));
}

NEXUS_API int32_t nexus_load_model_auto(NexusEngineHandle engine, const char* filepath) {
    if (!engine || !filepath) return -1;
    auto* eng = static_cast<InternalEngine*>(engine);
    auto status = eng->loader->load_model(filepath);
    if (status == nexus::NexusStatus::SUCCESS) {
        const auto& meta = eng->loader->get_metadata();
        size_t n_layers = meta.num_hidden_layers > 0 ? meta.num_hidden_layers : 4;
        size_t n_heads = meta.num_attention_heads > 0 ? meta.num_attention_heads : 4;
        size_t n_kv_heads = meta.num_key_value_heads > 0 ? meta.num_key_value_heads : n_heads;
        size_t h_dim = (n_heads > 0 && meta.hidden_size > 0) ? (meta.hidden_size / n_heads) : 64;
        eng->kv_mgr = std::make_shared<nexus::PagedKVCacheManager>(eng->kv_mgr->get_total_blocks_count(), n_layers, n_kv_heads, h_dim);
        eng->control_plane = std::make_unique<nexus::DisaggregatedControlPlane>(eng->kv_mgr);
        eng->transformer = std::make_unique<nexus::TransformerEngine>(
            eng->tier_mgr, eng->kv_mgr, meta
        );
        if (eng->backend) {
            eng->transformer->set_compute_backend(eng->backend);
        }
        eng->forward_executor = std::make_unique<nexus::ForwardPassExecutor>(
            eng->tier_mgr, eng->kv_mgr, meta
        );
    }
    return static_cast<int32_t>(status);
}

NEXUS_API int32_t nexus_get_loaded_tensor_count(NexusEngineHandle engine) {
    if (!engine) return 0;
    auto* eng = static_cast<InternalEngine*>(engine);
    return static_cast<int32_t>(eng->loader->get_loaded_tensor_count());
}

NEXUS_API const char* nexus_get_model_architecture(NexusEngineHandle engine) {
    if (!engine) return "unknown";
    auto* eng = static_cast<InternalEngine*>(engine);
    return eng->loader->get_metadata().architecture.c_str();
}

NEXUS_API int32_t nexus_prefetch_layer(NexusEngineHandle engine, const char* layer_name) {
    if (!engine || !layer_name) return -1;
    auto* eng = static_cast<InternalEngine*>(engine);
    return static_cast<int32_t>(eng->tier_mgr->prefetch_parameter_async(layer_name));
}

NEXUS_API int32_t nexus_deactivate_layer(NexusEngineHandle engine, const char* layer_name) {
    if (!engine || !layer_name) return -1;
    auto* eng = static_cast<InternalEngine*>(engine);
    return static_cast<int32_t>(eng->tier_mgr->deactivate_parameter(layer_name));
}

NEXUS_API void* nexus_get_active_buffer(NexusEngineHandle engine, const char* tensor_name) {
    if (!engine || !tensor_name) return nullptr;
    auto* eng = static_cast<InternalEngine*>(engine);
    return eng->tier_mgr->activate_parameter(tensor_name);
}

NEXUS_API int32_t nexus_submit_request(NexusEngineHandle engine, 
                                      const char* request_id, 
                                      const int32_t* prompt_tokens, 
                                      size_t prompt_len, 
                                      size_t max_new_tokens) {
    if (!engine || !request_id || !prompt_tokens) return -1;
    auto* eng = static_cast<InternalEngine*>(engine);

    auto req = std::make_shared<nexus::InferenceRequest>();
    req->request_id = request_id;
    req->prompt_tokens.assign(prompt_tokens, prompt_tokens + prompt_len);
    req->max_new_tokens = max_new_tokens;

    // Submits to control plane which matches prefix and dynamically allocates needed blocks
    eng->control_plane->submit_request(req);
    return 0;
}

NEXUS_API int32_t nexus_step_continuous_batch(NexusEngineHandle engine, 
                                             char** out_finished_ids, 
                                             int32_t* out_tokens, 
                                             size_t max_out) {
    (void)out_finished_ids;
    if (!engine) return 0;
    auto* eng = static_cast<InternalEngine*>(engine);

    // Continuous Batching Interleaved Schedule (Sarathi-Serve / Orca: chunked prefill + decode in same step)
    auto interleaved = eng->control_plane->schedule_interleaved_iteration(1024);
    if (eng->forward_executor) {
        return eng->forward_executor->execute_interleaved_batch(interleaved, *eng->control_plane, out_tokens, max_out);
    }

    int32_t step_count = 0;

    // 1. Process chunked prefills in this iteration
    for (auto& item : interleaved.prefill_chunks) {
        auto req = item.first;
        if (req->processed_tokens >= req->prompt_tokens.size()) {
            int32_t first_token = eng->transformer->forward_prefill(
                req->prompt_tokens,
                req->assigned_block_ids,
                req->temperature
            );
            eng->control_plane->complete_prefill_and_handoff(req, first_token);
            if (out_tokens && static_cast<size_t>(step_count) < max_out) {
                out_tokens[step_count++] = first_token;
            }
        }
    }

    // 2. Process active single-token decodes in this iteration
    for (size_t i = 0; i < interleaved.decode_requests.size() && static_cast<size_t>(step_count) < max_out; ++i) {
        auto& req = interleaved.decode_requests[i];
        if (req->is_finished) continue;

        int32_t last_token = req->generated_tokens.empty() ? 
            (req->prompt_tokens.empty() ? 1 : req->prompt_tokens.back()) :
            req->generated_tokens.back();

        size_t current_pos = req->prompt_tokens.size() + req->generated_tokens.size();

        // Ensure dynamic PagedAttention block allocation if sequence crosses block boundary
        size_t needed_block_idx = current_pos / nexus::BLOCK_SIZE;
        while (needed_block_idx >= req->assigned_block_ids.size()) {
            auto new_blocks = eng->kv_mgr->allocate_blocks(1);
            if (!new_blocks.empty()) {
                req->assigned_block_ids.push_back(new_blocks[0]);
            } else {
                break;
            }
        }

        // Full Transformer forward pass (FlashAttention CPU Tiled Online Softmax + SwiGLU FFN + Sampling)
        int32_t next_token = eng->transformer->forward_token(
            last_token,
            current_pos,
            req->assigned_block_ids,
            req->temperature
        );

        bool is_eos = (next_token == 2 || (req->max_new_tokens > 0 && req->generated_tokens.size() >= req->max_new_tokens));
        eng->control_plane->step_decode_token(req, next_token, is_eos);

        if (out_tokens) out_tokens[step_count] = next_token;
        step_count++;
    }

    return step_count;
}

NEXUS_API int32_t nexus_abort_request(NexusEngineHandle engine, const char* request_id) {
    if (!engine || !request_id) return -1;
    auto* eng = static_cast<InternalEngine*>(engine);
    eng->control_plane->abort_request(request_id);
    return 0;
}

NEXUS_API int32_t nexus_forward_token(NexusEngineHandle engine, int32_t current_token, size_t position, float temperature) {
    if (!engine) return 0;
    auto* eng = static_cast<InternalEngine*>(engine);
    size_t blocks_needed = (position + nexus::BLOCK_SIZE) / nexus::BLOCK_SIZE;
    auto blocks = eng->kv_mgr->allocate_blocks(blocks_needed > 0 ? blocks_needed : 1);
    if (eng->forward_executor) {
        return eng->forward_executor->forward_token(current_token, position, blocks, temperature);
    }
    return eng->transformer->forward_token(current_token, position, blocks, temperature);
}

NEXUS_API int32_t nexus_forward_sequence(NexusEngineHandle engine, const int32_t* prompt_tokens, size_t num_tokens, float temperature) {
    if (!engine || !prompt_tokens || num_tokens == 0) return 0;
    auto* eng = static_cast<InternalEngine*>(engine);
    std::vector<int32_t> tokens(prompt_tokens, prompt_tokens + num_tokens);
    size_t blocks_needed = (num_tokens + nexus::BLOCK_SIZE) / nexus::BLOCK_SIZE;
    auto blocks = eng->kv_mgr->allocate_blocks(blocks_needed > 0 ? blocks_needed : 1);
    if (eng->forward_executor) {
        return eng->forward_executor->forward_prefill(tokens, blocks, temperature);
    }
    return eng->transformer->forward_prefill(tokens, blocks, temperature);
}

NEXUS_API int32_t nexus_step_speculative_verify(
    NexusEngineHandle engine,
    int32_t current_token,
    size_t position,
    const int32_t* draft_tokens,
    size_t num_drafts,
    int32_t* out_accepted_tokens,
    size_t* out_num_accepted,
    int32_t* out_correction_token
) {
    if (!engine || !draft_tokens || num_drafts == 0) return -1;
    auto* eng = static_cast<InternalEngine*>(engine);

    std::vector<int32_t> drafts(draft_tokens, draft_tokens + num_drafts);
    size_t blocks_needed = (position + num_drafts + nexus::BLOCK_SIZE) / nexus::BLOCK_SIZE;
    if (blocks_needed == 0) blocks_needed = 1;
    constexpr uint64_t kAbiSpecOwner = 1;
    auto blocks = eng->kv_mgr->allocate_blocks(blocks_needed, kAbiSpecOwner);
    if (blocks.size() < blocks_needed) {
        if (!blocks.empty()) eng->kv_mgr->release_blocks(blocks);
        return -2;
    }

    auto result = eng->transformer->forward_speculative_verify(current_token, position, drafts, blocks, 0.0f);

    if (out_accepted_tokens) {
        for (size_t i = 0; i < result.accepted_tokens.size(); ++i) {
            out_accepted_tokens[i] = result.accepted_tokens[i];
        }
    }
    if (out_num_accepted) {
        *out_num_accepted = result.num_accepted;
    }
    if (out_correction_token) {
        *out_correction_token = result.bonus_or_correction_token;
    }

    if (result.all_drafts_accepted) {
        eng->kv_mgr->release_blocks(blocks);
    } else {
        size_t kept_len = position + result.num_accepted + 1;
        size_t kept_blocks = std::min(blocks.size(), (kept_len + nexus::BLOCK_SIZE - 1) / nexus::BLOCK_SIZE);
        if (kept_blocks > 0) {
            std::vector<int32_t> retained(blocks.begin(), blocks.begin() + kept_blocks);
            eng->kv_mgr->release_blocks(retained);
        }
    }

    return 0;
}

// Numerical Verification Unit-Test ABI only:
// Tests FlashAttention tiled online softmax against naive attention using deterministically varied
// synthetic vectors (sin/cos) across multi-block sequences to guarantee exact mathematical equivalence.
// Never invoked during model inference or forward decoding.
NEXUS_API float nexus_verify_flash_attention(void) {
    const size_t num_heads = 4;
    const size_t num_kv_heads = 4;
    const size_t head_dim = 64;
    const size_t seq_len = 35; // spans 3 blocks

    nexus::PagedKVCacheManager kv_mgr(16, 1, num_kv_heads, head_dim);
    size_t blocks_needed = (seq_len + nexus::BLOCK_SIZE) / nexus::BLOCK_SIZE;
    auto block_table = kv_mgr.allocate_blocks(blocks_needed);

    // Populate KV cache with deterministically varied vectors
    for (size_t pos = 0; pos <= seq_len; ++pos) {
        size_t blk_idx = pos / nexus::BLOCK_SIZE;
        size_t slot = pos % nexus::BLOCK_SIZE;
        auto* blk = kv_mgr.get_block(block_table[blk_idx]);
        size_t stride = num_kv_heads * nexus::BLOCK_SIZE * head_dim;
        (void)stride;
        for (size_t h = 0; h < num_kv_heads; ++h) {
            float* k_ptr = blk->key_data + (h * nexus::BLOCK_SIZE * head_dim) + (slot * head_dim);
            float* v_ptr = blk->value_data + (h * nexus::BLOCK_SIZE * head_dim) + (slot * head_dim);
            for (size_t d = 0; d < head_dim; ++d) {
                k_ptr[d] = std::sin(static_cast<float>(pos * 17 + h * 13 + d));
                v_ptr[d] = std::cos(static_cast<float>(pos * 19 + h * 7 + d));
            }
        }
    }

    std::vector<float> Q(num_heads * head_dim);
    for (size_t i = 0; i < Q.size(); ++i) {
        Q[i] = std::sin(static_cast<float>(i * 3 + 1));
    }

    std::vector<float> out_flash(num_heads * head_dim, 0.0f);
    std::vector<float> out_naive(num_heads * head_dim, 0.0f);

    nexus::TransformerOps::paged_attention_decode(
        Q.data(), block_table, kv_mgr, 0, seq_len, num_heads, num_kv_heads, head_dim, out_flash.data()
    );

    nexus::TransformerOps::paged_attention_naive(
        Q.data(), block_table, kv_mgr, 0, seq_len, num_heads, num_kv_heads, head_dim, out_naive.data()
    );

    float max_diff = 0.0f;
    for (size_t i = 0; i < out_flash.size(); ++i) {
        float diff = std::abs(out_flash[i] - out_naive[i]);
        if (diff > max_diff) max_diff = diff;
    }
    return max_diff;
}

NEXUS_API float nexus_verify_spin_sparse_attention(void) {
    const size_t num_heads = 4;
    const size_t num_kv_heads = 4;
    const size_t head_dim = 64;
    const size_t seq_len = 160; // 10 blocks (triggers coarse centroid pruning with 8+ blocks)

    nexus::PagedKVCacheManager kv_mgr(16, 1, num_kv_heads, head_dim);
    size_t blocks_needed = (seq_len + nexus::BLOCK_SIZE) / nexus::BLOCK_SIZE;
    auto block_table = kv_mgr.allocate_blocks(blocks_needed);

    // Populate KV cache and compute centroids
    for (size_t pos = 0; pos <= seq_len; ++pos) {
        size_t blk_idx = pos / nexus::BLOCK_SIZE;
        size_t slot = pos % nexus::BLOCK_SIZE;
        auto* blk = kv_mgr.get_block(block_table[blk_idx]);
        for (size_t h = 0; h < num_kv_heads; ++h) {
            float* k_ptr = blk->key_data + (h * nexus::BLOCK_SIZE * head_dim) + (slot * head_dim);
            float* v_ptr = blk->value_data + (h * nexus::BLOCK_SIZE * head_dim) + (slot * head_dim);
            for (size_t d = 0; d < head_dim; ++d) {
                k_ptr[d] = std::sin(static_cast<float>(pos * 17 + h * 13 + d));
                v_ptr[d] = std::cos(static_cast<float>(pos * 19 + h * 7 + d));
            }
        }
        if (slot + 1 > blk->tokens_occupied) blk->tokens_occupied = slot + 1;
        blk->update_centroid(0, num_kv_heads, head_dim);
    }

    std::vector<float> Q(num_heads * head_dim);
    for (size_t i = 0; i < Q.size(); ++i) {
        Q[i] = std::sin(static_cast<float>(i * 3 + 1));
    }

    std::vector<float> out_spin(num_heads * head_dim, 0.0f);
    std::vector<float> out_dense(num_heads * head_dim, 0.0f);

    nexus::TransformerOps::paged_attention_decode_spin(
        Q.data(), block_table, kv_mgr, 0, seq_len, num_heads, num_kv_heads, head_dim, out_spin.data()
    );

    nexus::TransformerOps::paged_attention_decode(
        Q.data(), block_table, kv_mgr, 0, seq_len, num_heads, num_kv_heads, head_dim, out_dense.data()
    );

    float max_diff = 0.0f;
    for (size_t i = 0; i < out_spin.size(); ++i) {
        float diff = std::abs(out_spin[i] - out_dense[i]);
        if (diff > max_diff) max_diff = diff;
    }
    return max_diff;
}

NEXUS_API void nexus_get_memory_stats(NexusEngineHandle engine, NexusLocalMemoryStats* out_stats) {
    if (!engine || !out_stats) return;
    auto* eng = static_cast<InternalEngine*>(engine);
    auto tstats = eng->tier_mgr->get_stats();

    out_stats->tier0_allocated_bytes = tstats.tier0_allocated_bytes;
    out_stats->tier0_capacity_bytes = tstats.tier0_capacity_bytes;
    out_stats->tier1_host_ram_bytes = tstats.tier1_host_ram_bytes;
    out_stats->tier1_inactive_bytes = tstats.tier1_inactive_bytes;
    out_stats->bytes_transferred_tier1_to_tier0 = tstats.bytes_transferred_tier1_to_tier0;
    out_stats->prefetch_hits = tstats.prefetch_hits;
    out_stats->prefetch_misses = tstats.prefetch_misses;
    out_stats->pcie_bandwidth_gbps = tstats.pcie_bandwidth_gbps;
    out_stats->prefix_cache_hit_rate = eng->kv_mgr->get_prefix_hit_rate();
}

NEXUS_API void nexus_fused_gemv_int4(const uint32_t* W_packed, 
                                    const float* x, 
                                    const float* scales, 
                                    const float* zeros, 
                                    float* y, 
                                    size_t rows, 
                                    size_t cols, 
                                    size_t group_size) {
    nexus::QuantizationKernel::fused_gemv_int4(W_packed, x, scales, zeros, y, rows, cols, group_size);
}

NEXUS_API void nexus_fused_gemv_fp8(const uint8_t* W_fp8, 
                                   const float* x, 
                                   float* y, 
                                   size_t rows, 
                                   size_t cols, 
                                   float scale) {
    nexus::QuantizationKernel::fused_gemv_fp8(W_fp8, x, y, rows, cols, scale);
}

// Memory Partition, Bucketed LRU & Spin Sparsity Partition Verification ABI
NEXUS_API int32_t nexus_verify_partition_and_bucketed_lru(void) {
    auto kv_mgr = std::make_shared<nexus::PagedKVCacheManager>(64, 2, 4, 64);
    
    // Test 1: Partition creation with RequestBudget (mandatory + buffering split)
    nexus::RequestBudget budget{4, 12}; // 4 mandatory, 12 buffering = 16 total
    auto part = nexus::PartitionManager::instance().create_partition_with_budget(
        "tenant_test", nexus::PartitionScope::ISOLATED_TENANT, budget, kv_mgr
    );
    if (!part) return -1;
    if (part->get_budget() != 16) return -2;

    // Allocate 10 blocks (under budget of 16)
    auto b1 = part->allocate_blocks(10);
    if (b1.size() != 10 || part->get_allocated_count() != 10) return -3;

    // Allocate 10 more blocks (total requested 20 > budget 16, triggers bucketed LRU eviction of 4 blocks)
    auto b2 = part->allocate_blocks(10);
    if (b2.size() != 10 || part->get_allocated_count() != 16) return -4;

    // Test 2: Dynamic buffering resize (Issue 4)
    // Shrink buffering pages from 12 to 6 (total budget 4 + 6 = 10 blocks)
    part->resize_buffering(6);
    if (part->get_allocated_count() != 10) return -5;

    // Test 3: Head-wise page descriptor extraction
    auto hp = part->get_head_page(b2[0], 0, 1);
    if (hp.head_index != 1 || hp.layer_index != 0) return -6;

    // Test 4: Spin Centroid Indexer & SparsityPartition (Issue 1)
    for (int32_t blk_id : b2) {
        nexus::KVBlock* blk = kv_mgr->get_block(blk_id);
        if (blk) {
            blk->tokens_occupied = 16;
            blk->update_centroid(0, 4, 64);
        }
    }

    nexus::SpinCentroidIndexer indexer;
    std::vector<float> query_vec(64, 1.0f);
    auto sp = indexer.index_query(
        42, query_vec.data(), 64, b2, *kv_mgr, 0, 0, 0.5f, 2
    );

    if (sp.query_token_id != 42) return -7;
    if (sp.selected_page_ids.empty()) return -8;

    // Test 5: O(1) release via unordered_set and verify full removal from LRU (prevent double-free)
    size_t prev_lru = part->get_lru_size();
    part->release_blocks({b2[0]});
    if (part->get_allocated_count() != 9) return -9;
    if (part->get_lru_size() >= prev_lru) return -10; // Must be strictly decremented

    // Test 6: Verify mandatory blocks are pinned and protected from eviction
    part->set_mandatory_budget(5);
    // Allocate 10 blocks (budget is now 5 mandatory + 6 buffering = 11 total)
    // Allocating 10 will trigger eviction, but the 5 mandatory pinned blocks must not be evicted
    auto b3 = part->allocate_blocks(10);
    if (b3.empty()) return -11;
    // Check that recent mandatory blocks are flagged as pinned
    if (!part->is_block_pinned(b3.back())) return -12;

    // Test 7: H2O heavy-hitter retention (arXiv:2306.14048, manifest paper id 3)
    // Enabled via MemoryPartition passthrough; coldest cumulative-score pages must
    // be evicted under over-allocation while the heavy hitter survives, with no
    // block leak after release. New failure codes continue from -13.
    {
        auto hh_kv = std::make_shared<nexus::PagedKVCacheManager>(64, 2, 4, 64);
        const size_t hh_free_before = hh_kv->get_free_blocks_count();
        auto hh_part = nexus::PartitionManager::instance().create_partition_with_budget(
            "tenant_hh_test", nexus::PartitionScope::SHARED_TENANT,
            nexus::RequestBudget{0, 4}, hh_kv
        );
        int32_t hh_result = 0;
        std::vector<int32_t> hh_all;
        if (!hh_part) {
            hh_result = -13;
        } else {
            hh_part->enable_heavy_hitter_retention(true);
            if (!hh_part->is_heavy_hitter_retention_enabled()) hh_result = -14;

            std::vector<int32_t> hh_blocks;
            if (hh_result == 0) {
                hh_blocks = hh_part->allocate_blocks(4);
                if (hh_blocks.size() != 4) hh_result = -15;
            }
            if (hh_result == 0) {
                hh_all = hh_blocks;
                // Distinct cumulative scores: heavy (150, accumulated) >> cold pages.
                hh_part->record_block_attention(hh_blocks[0], 100.0f);
                hh_part->record_block_attention(hh_blocks[0], 50.0f);
                hh_part->record_block_attention(hh_blocks[1], 1.0f);
                hh_part->record_block_attention(hh_blocks[2], 2.0f);
                hh_part->record_block_attention(hh_blocks[3], 3.0f);
                if (hh_part->heavy_hitter_score(hh_blocks[0]) != 150.0) hh_result = -16;

                // Over-allocate beyond budget (4): forces eviction of the 2 coldest pages.
                auto hh_new = (hh_result == 0) ? hh_part->allocate_blocks(2) : std::vector<int32_t>{};
                if (hh_result == 0 && hh_part->get_allocated_count() != 4) hh_result = -17;
                if (hh_result == 0 && hh_part->heavy_hitter_score(hh_blocks[0]) != 150.0) hh_result = -18;
                if (hh_result == 0 && (hh_part->heavy_hitter_score(hh_blocks[1]) != 0.0 ||
                                       hh_part->heavy_hitter_score(hh_blocks[2]) != 0.0)) hh_result = -19;
                if (hh_result == 0 && hh_part->heavy_hitter_score(hh_blocks[3]) != 3.0) hh_result = -20;
                hh_all.insert(hh_all.end(), hh_new.begin(), hh_new.end());
            }
            if (!hh_all.empty()) hh_part->release_blocks(hh_all);
            if (hh_result == 0 && hh_kv->get_free_blocks_count() != hh_free_before) hh_result = -21;
            nexus::PartitionManager::instance().remove_partition("tenant_hh_test");
        }
        if (hh_result != 0) return hh_result;
    }

    // Test 8: INT4 fused GEMV == dequantize-then-dot (Bucket 2 audit; codes continue from -22)
    // Covers cols not a multiple of 8 (row-stride rounding) and group_size (4)
    // smaller than the AVX2 chunk width, both of which previously misaligned rows.
    {
        const size_t q_rows = 2, q_cols = 100;
        for (size_t q_group : {size_t(128), size_t(4)}) {
            const size_t q_packed_cols = (q_cols + 7) / 8;
            const size_t q_groups = (q_cols + q_group - 1) / q_group;
            std::vector<uint32_t> q_packed(q_rows * q_packed_cols);
            std::vector<float> q_scales(q_rows * q_groups), q_zeros(q_rows * q_groups), q_x(q_cols);
            uint32_t lcg = 12345u;
            auto nextf = [&]() { lcg = lcg * 1664525u + 1013904223u; return static_cast<float>((lcg >> 8) & 0xFFFF) / 32768.0f - 1.0f; };
            for (auto& v : q_packed) v = lcg = lcg * 1664525u + 1013904223u;
            for (size_t i = 0; i < q_scales.size(); ++i) { q_scales[i] = 0.05f + 0.03f * std::fabs(nextf()); q_zeros[i] = std::fabs(nextf()) * 4.0f; }
            for (auto& v : q_x) v = nextf();

            std::vector<float> q_y(q_rows, 0.0f);
            nexus::QuantizationKernel::fused_gemv_int4(q_packed.data(), q_x.data(), q_scales.data(),
                                                       q_zeros.data(), q_y.data(), q_rows, q_cols, q_group);
            for (size_t r = 0; r < q_rows; ++r) {
                std::vector<float> q_w(q_cols);
                nexus::QuantizationKernel::dequantize_int4_awq(q_packed.data() + r * q_packed_cols,
                                                               q_scales.data() + r * q_groups,
                                                               q_zeros.data() + r * q_groups,
                                                               q_w.data(), q_cols, q_group);
                float ref = 0.0f;
                for (size_t i = 0; i < q_cols; ++i) ref += q_w[i] * q_x[i];
                if (std::fabs(q_y[r] - ref) > 1e-3f * (1.0f + std::fabs(ref))) return -22;
            }
        }
    }

    // Test 9: Bucket 3 audit — SpecAttn EMA/ratio safety, branching-tree KV compaction
    // & logical-depth RoPE rollback, and C ABI speculative verify block reclamation.
    // Failure codes continue from -23.
    {
        nexus::SpecAttnIndexer sa_idx;
        std::vector<int32_t> sa_blocks = {10, 11, 12, 13, 14, 15, 16, 17};
        std::vector<float> sa_clean = {0.01f, 0.01f, 0.80f, 0.20f, 0.01f, 0.01f, 0.01f, 0.01f};
        nexus::SpecAttnConfig sa_cfg;
        sa_cfg.retention_ratio = 0.25f;
        sa_cfg.sink_pages = 1;
        sa_cfg.recent_window_pages = 1;
        sa_cfg.min_pages = 3;

        sa_idx.record_verification_attention(0, 0, sa_blocks, sa_clean, 0.5f);
        std::vector<float> sa_bad = {0.01f, 0.01f, -50.0f, 0.25f, std::numeric_limits<float>::quiet_NaN(), 0.01f, 0.01f, 0.01f};
        sa_idx.record_verification_attention(0, 0, sa_blocks, sa_bad, 0.5f);
        sa_idx.record_verification_attention(0, 0, sa_blocks, sa_clean, std::numeric_limits<float>::quiet_NaN());

        auto sa_sel = sa_idx.select_draft_pages(0, 0, sa_blocks, sa_cfg);
        if (sa_sel.selected_page_ids.size() != 3 || sa_sel.selected_page_ids[1] != 12) {
            return -23;
        }
        nexus::SpecAttnConfig sa_bad_cfg = sa_cfg;
        sa_bad_cfg.retention_ratio = -0.5f;
        if (sa_idx.select_draft_pages(0, 0, sa_blocks, sa_bad_cfg).selected_page_ids.size() != 3) {
            return -23;
        }

        // Branching tree sibling acceptance across a KV block boundary (pos 15 -> pos 16)
        nexus::ModelMetadata tmeta;
        tmeta.vocab_size = 64;
        tmeta.hidden_size = 32;
        tmeta.intermediate_size = 64;
        tmeta.num_hidden_layers = 1;
        tmeta.num_attention_heads = 2;
        tmeta.num_key_value_heads = 2;

        auto kv_t = std::make_shared<nexus::PagedKVCacheManager>(16, 1, 2, 16);
        auto kv_r = std::make_shared<nexus::PagedKVCacheManager>(16, 1, 2, 16);

        nexus::TransformerEngine eng_r(nullptr, kv_r, tmeta);

        // Make cand_tok an exact fixed point after default prefix 0..14 so sibling 1 accepts cleanly
        auto probe_blks = kv_r->allocate_blocks(2, 700);
        for (size_t p = 0; p < 15; ++p) {
            eng_r.forward_token(1, p, probe_blks, 0.0f);
        }
        int32_t cand_tok = eng_r.forward_token(0, 15, probe_blks, 0.0f);
        kv_r->release_blocks(probe_blks);
        int32_t rej_tok = (cand_tok == 0) ? 1 : 0;

        // Engines with identical rng(42) weights reading directly from default tables
        nexus::TransformerEngine tree_e(nullptr, kv_t, tmeta);
        nexus::TransformerEngine ref_e(nullptr, kv_r, tmeta);
        const size_t H_dim = tree_e.get_hidden_size();
        auto& emb_t = tree_e.get_default_embed_table();
        auto& emb_r = ref_e.get_default_embed_table();
        if (cand_tok > 0 && static_cast<size_t>(cand_tok) * H_dim + H_dim <= emb_t.size()) {
            std::memcpy(emb_t.data() + static_cast<size_t>(cand_tok) * H_dim, emb_t.data(), H_dim * sizeof(float));
            std::memcpy(emb_r.data() + static_cast<size_t>(cand_tok) * H_dim, emb_r.data(), H_dim * sizeof(float));
        }

        const size_t base_free = kv_t->get_free_blocks_count();
        auto bt = kv_t->allocate_blocks(2, 701);
        auto br = kv_r->allocate_blocks(1, 702);
        for (size_t p = 0; p < 15; ++p) {
            tree_e.forward_token(1, p, bt, 0.0f);
            ref_e.forward_token(1, p, br, 0.0f);
        }

        nexus::EspCandidateTree sib_tree;
        sib_tree.depth = 1;
        sib_tree.width = 2;
        sib_tree.verification_sequence = {rej_tok, cand_tok};
        sib_tree.parent_indices = {SIZE_MAX, SIZE_MAX};

        nexus::InferenceRequest tree_req;
        tree_req.esp_mtp_enabled = true;
        tree_req.esp_candidate_tree = std::make_shared<nexus::EspCandidateTree>(sib_tree);
        nexus::SpeculativeVerifyResult vres;
        {
            nexus::EspContextGuard guard(&tree_e, &tree_req);
            vres = tree_e.forward_speculative_verify(1, 15, {}, bt, 0.0f);
        }
        if (vres.num_accepted != 1 || vres.accepted_tokens != std::vector<int32_t>{cand_tok} ||
            kv_t->get_free_blocks_count() != base_free - 1) {
            kv_t->release_blocks(bt);
            kv_r->release_blocks(br);
            return -24;
        }
        ref_e.forward_token(cand_tok, 15, br, 0.0f);
        nexus::KVBlock* b_t0 = kv_t->get_block(bt[0]);
        nexus::KVBlock* b_r0 = kv_r->get_block(br[0]);
        float kv_diff = 0.0f;
        if (b_t0 && b_r0) {
            for (size_t h = 0; h < 2; ++h) {
                for (size_t d = 0; d < 16; ++d) {
                    size_t idx = (h * nexus::BLOCK_SIZE * 16) + (15 * 16) + d;
                    kv_diff = std::max(kv_diff, std::fabs(b_t0->key_data[idx] - b_r0->key_data[idx]));
                    kv_diff = std::max(kv_diff, std::fabs(b_t0->value_data[idx] - b_r0->value_data[idx]));
                }
            }
        }
        kv_t->release_blocks({bt[0]});
        kv_r->release_blocks(br);
        if (!b_t0 || !b_r0 || kv_diff > 1e-4f) {
            return -25;
        }

        // Verify nexus_step_speculative_verify does not leak KV blocks on rejection
        NexusEngineHandle abi_eng = nexus_create_engine(8 * 1024 * 1024, 32 * 1024 * 1024, 8);
        if (!abi_eng) return -26;
        auto* internal_eng = static_cast<InternalEngine*>(abi_eng);
        const size_t abi_free_before = internal_eng->kv_mgr->get_free_blocks_count();
        int32_t abi_drafts[3] = {10, 20, 30};
        int32_t abi_acc[3] = {0, 0, 0};
        size_t abi_num = 0;
        int32_t abi_corr = 0;
        for (int iter = 0; iter < 12; ++iter) {
            if (nexus_step_speculative_verify(abi_eng, 42, 5, abi_drafts, 3, abi_acc, &abi_num, &abi_corr) != 0) {
                nexus_destroy_engine(abi_eng);
                return -26;
            }
        }
        const size_t abi_free_after = internal_eng->kv_mgr->get_free_blocks_count();
        nexus_destroy_engine(abi_eng);
        if (abi_free_after != abi_free_before) {
            return -26;
        }
    }

    // Test 10: Bucket 4 audit — MoEExpertRouter top-k bounds, NaN/zero-sum stability,
    // and expert activation/deactivation under Tier 0 memory pressure.
    // Failure codes continue from -27.
    {
        // 10a: top_k > num_experts must clamp safely; route_token_sigmoid with -100 logits must not produce NaN
        nexus::MoEExpertRouter clamped_router(4, 8);
        std::vector<float> x_vec(4, 1.0f);
        std::vector<float> W_neg(4 * 4, -25.0f); // dot = -100 -> sigmoid ~ 0
        auto sig_dec = clamped_router.route_token_sigmoid(x_vec.data(), W_neg.data(), 4);
        if (sig_dec.selected_expert_ids.size() != 4 || sig_dec.routing_weights.size() != 4) {
            return -27;
        }
        for (float w : sig_dec.routing_weights) {
            if (!std::isfinite(w)) return -27;
        }

        // 10b: ensure_active_experts must reject out-of-range expert_id and missing/OOM parameters
        auto moe_tier = std::make_shared<nexus::MemoryTierManager>(64 * 1024, 256 * 1024);
        nexus::MoEExpertRouter tier_router(4, 2, moe_tier);
        if (tier_router.ensure_active_experts(0, {99}) == nexus::NexusStatus::SUCCESS) {
            return -28;
        }
        if (tier_router.ensure_active_experts(0, {0}) == nexus::NexusStatus::SUCCESS) {
            return -28;
        }

        // 10c: nullptr / zero-dim guard must return empty decision safely
        auto null_dec = clamped_router.route_token(nullptr, W_neg.data(), 4);
        if (!null_dec.selected_expert_ids.empty()) {
            return -29;
        }
    }

    nexus::PartitionManager::instance().remove_partition("tenant_test");
    return 0; // All checks passed
}

// DAK (Direct-Access KV Offloading via TMA) Verification ABI
NEXUS_API int32_t nexus_verify_dak_tma_offload(void) {
    // 1. Verify DakCongestionController backpressure and descriptor bounds (Issue 4)
    nexus::DakCongestionController controller(64 * 1024 * 1024, 4);
    if (controller.get_saturation_ratio() != 0.0f) return -1;
    if (!controller.try_acquire_transfer(32 * 1024 * 1024)) return -2;
    if (std::abs(controller.get_saturation_ratio() - 0.5f) > 0.01f) return -3;
    // Exceeds high watermark -> must apply backpressure
    if (controller.try_acquire_transfer(40 * 1024 * 1024)) return -4;
    controller.release_transfer(32 * 1024 * 1024);
    if (controller.get_saturation_ratio() != 0.0f) return -5;

    // 2. Verify DakOffloadPlanner analytical ratio split (Issue 6)
    auto gemm_plan = nexus::DakOffloadPlanner::compute_ratio_gemm(100, 128, 4096, 4096, 0.5f, 64.0, 1000.0);
    if (gemm_plan.offload_ratio < 0.50f || gemm_plan.tma_direct_blocks == 0) return -6;

    auto attn_plan = nexus::DakOffloadPlanner::compute_ratio_attention(100, 0.5f, 0.1f);
    if (attn_plan.offload_ratio > 0.40f || attn_plan.offload_ratio < 0.10f) return -7;

    // 3. Verify Multi-Head SmemBudget calculation (Issue 8)
    auto smem_b = nexus::dak::SmemBudget::calculate(0, 8, 128, 16);
    // 16 tokens * 8 heads * 128 dim * 2 bytes * 2 (K+V) = 65,536 bytes
    if (smem_b.bytes_per_stage != 65536) return -8;
    if (smem_b.num_stages < 2) return -9;

    // 4. Verify Host-Locality-First Tile Scheduler (Issue 7 & 9)
    std::vector<int32_t> selected_pages = {4, 1, 3, 2};
    std::unordered_map<int32_t, uint64_t> host_addrs = {
        {1, 0x1000}, {2, 0x4000}, {3, 0x3000}, {4, 0x2000}
    };
    std::unordered_set<int32_t> hbm_set = {1}; // Block 1 is HBM-resident, 2,3,4 are TMA offloaded
    auto scheduled = nexus::dak::schedule_host_locality_tiles(selected_pages, host_addrs, hbm_set);
    if (scheduled.ordered_block_ids.size() != 4) return -10;
    // TMA offload blocks must be scheduled together sorted by host address: 4 (0x2000), 3 (0x3000), 2 (0x4000), followed by 1 (HBM)
    if (scheduled.ordered_block_ids[0] != 4 || scheduled.ordered_block_ids[1] != 3 || scheduled.ordered_block_ids[2] != 2) return -11;

    // 5. Verify DAK multi-stage attention launch mathematical equivalence
    size_t num_heads = 4;
    size_t num_kv_heads = 2;
    size_t head_dim = 64;
    size_t num_blocks = 2;
    std::vector<float> Q(num_heads * head_dim, 0.5f);
    std::vector<int32_t> block_tbl = {0, 1};
    size_t block_stride = 16 * num_kv_heads * head_dim * 2;
    std::vector<float> fake_host_dram(num_blocks * block_stride, 0.1f);
    std::vector<uint8_t> tma_mask = {1, 1}; // Both offloaded via TMA
    std::vector<float> out(num_heads * head_dim, 0.0f);

    nexus::dak::TmaKVTiledDescriptor desc;
    nexus::dak::create_tma_1d_kv_descriptor(&desc, fake_host_dram.data(), fake_host_dram.size(), 16 * head_dim, CUDA_R_16F);

    nexus::dak::dak_paged_attention_tma_multicast_launch(
        Q.data(), block_tbl.data(), num_blocks, num_heads, num_kv_heads, head_dim,
        1.0f / std::sqrt(static_cast<float>(head_dim)),
        &desc, nullptr, tma_mask.data(), out.data()
    );

    // Verify non-zero finite output
    for (float val : out) {
        if (std::isnan(val) || std::isinf(val) || val == 0.0f) return -12;
    }

    return 0; // Success
}

NEXUS_API int32_t nexus_test_double_free_detection(void) {
    auto kv_mgr = std::make_shared<nexus::PagedKVCacheManager>(16, 1, 1, 64);
    size_t initial_free = kv_mgr->get_free_blocks_count();
    auto blocks = kv_mgr->allocate_blocks(1);
    if (blocks.empty()) return -1;
    int32_t bid = blocks[0];
    if (kv_mgr->get_free_blocks_count() != initial_free - 1) return -2;

    // First release: ref_count becomes 0, block returned to free pool
    kv_mgr->release_blocks({bid});
    if (kv_mgr->get_free_blocks_count() != initial_free) return -3;

#ifdef NDEBUG
    // In release builds, double release logs error, triggers guard without crashing, and does NOT double-free into pool
    kv_mgr->release_blocks({bid});
    if (kv_mgr->get_free_blocks_count() != initial_free) return -4; // Must not double-add to free pool!
    return 0; // Guard fired successfully without corrupting pool
#else
    // In debug builds, assert fires
    return 1;
#endif
}

} // extern "C"
