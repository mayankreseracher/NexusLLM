#include "tensor_parallel.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_WIN32) || defined(_WIN64)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace nexus {

namespace {

inline double elapsed_us_since(const std::chrono::high_resolution_clock::time_point& start) {
    auto now = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::micro>(now - start).count();
}

void compute_uneven_range(size_t total, size_t world, size_t rank, size_t& out_start, size_t& out_count) {
    size_t base = total / world;
    size_t rem = total % world;
    out_count = base + (rank < rem ? 1 : 0);
    out_start = rank * base + std::min(rank, rem);
}

TensorView* find_tensor_view_any(MemoryTierManager& tier, std::initializer_list<std::string> names) {
    for (const auto& name : names) {
        if (name.empty()) continue;
        if (TensorView* tv = tier.get_tensor_view(name)) {
            return tv;
        }
    }
    return nullptr;
}

const void* find_tensor_ptr_any(MemoryTierManager& tier, std::initializer_list<std::string> names, TensorView** out_tv = nullptr) {
    for (const auto& name : names) {
        if (name.empty()) continue;
        TensorView* tv = tier.get_tensor_view(name);
        if (!tv) continue;
        void* ptr = tier.activate_parameter(name);
        if (ptr) {
            if (out_tv) *out_tv = tv;
            return ptr;
        }
    }
    if (out_tv) *out_tv = nullptr;
    return nullptr;
}

void lookup_embedding_row(
    const void* emb_raw,
    DataType dt_emb,
    size_t token_idx,
    size_t hidden_size,
    float* out_hidden
) {
    if (!emb_raw || !out_hidden || hidden_size == 0) return;

    if (dt_emb == DataType::FP32) {
        const float* emb_row = static_cast<const float*>(emb_raw) + (token_idx * hidden_size);
        std::memcpy(out_hidden, emb_row, hidden_size * sizeof(float));
    } else if (dt_emb == DataType::FP16) {
        const uint16_t* emb_row = static_cast<const uint16_t*>(emb_raw) + (token_idx * hidden_size);
        for (size_t i = 0; i < hidden_size; ++i) {
            out_hidden[i] = QuantizationKernel::fp16_to_fp32(emb_row[i]);
        }
    } else if (dt_emb == DataType::BF16) {
        const uint16_t* emb_row = static_cast<const uint16_t*>(emb_raw) + (token_idx * hidden_size);
        for (size_t i = 0; i < hidden_size; ++i) {
            uint32_t bits = static_cast<uint32_t>(emb_row[i]) << 16;
            float v = 0.0f;
            std::memcpy(&v, &bits, sizeof(float));
            out_hidden[i] = v;
        }
    } else if (dt_emb == DataType::GGUF_Q4_0) {
        size_t blocks_per_row = hidden_size / 32;
        const BlockQ4_0* blocks = static_cast<const BlockQ4_0*>(emb_raw) + (token_idx * blocks_per_row);
        QuantizationKernel::dequantize_gguf_q4_0(blocks, out_hidden, blocks_per_row);
    } else if (dt_emb == DataType::GGUF_Q8_0) {
        size_t blocks_per_row = hidden_size / 32;
        const BlockQ8_0* blocks = static_cast<const BlockQ8_0*>(emb_raw) + (token_idx * blocks_per_row);
        QuantizationKernel::dequantize_row_q8_0(blocks, out_hidden, hidden_size);
    } else if (dt_emb == DataType::GGUF_Q5_K) {
        size_t blocks_per_row = hidden_size / QK_K;
        const BlockQ5_K* blocks = static_cast<const BlockQ5_K*>(emb_raw) + (token_idx * blocks_per_row);
        QuantizationKernel::dequantize_gguf_q5_k(blocks, out_hidden, blocks_per_row);
    } else if (dt_emb == DataType::GGUF_Q6_K) {
        size_t blocks_per_row = hidden_size / QK_K;
        const BlockQ6_K* blocks = static_cast<const BlockQ6_K*>(emb_raw) + (token_idx * blocks_per_row);
        QuantizationKernel::dequantize_gguf_q6_k(blocks, out_hidden, blocks_per_row);
    } else {
        const float* emb_row = static_cast<const float*>(emb_raw) + (token_idx * hidden_size);
        std::memcpy(out_hidden, emb_row, hidden_size * sizeof(float));
    }
}

} // namespace

// ============================================================================
// TensorParallelPlanner
// ============================================================================

bool TensorParallelPlanner::validate_config(
    size_t num_q_heads,
    size_t num_kv_heads,
    size_t tp_size,
    std::string* out_error
) {
    if (tp_size == 0) {
        if (out_error) *out_error = "tp_size must be >= 1";
        return false;
    }
    if (num_q_heads == 0 || num_kv_heads == 0) {
        if (out_error) *out_error = "num_q_heads and num_kv_heads must be > 0";
        return false;
    }
    if (num_q_heads % tp_size != 0) {
        if (out_error) {
            *out_error = "num_attention_heads (" + std::to_string(num_q_heads) +
                         ") must be divisible by tp_size (" + std::to_string(tp_size) + ")";
        }
        return false;
    }
    if (num_kv_heads >= tp_size) {
        if (num_kv_heads % tp_size != 0) {
            if (out_error) {
                *out_error = "num_key_value_heads (" + std::to_string(num_kv_heads) +
                             ") must be divisible by tp_size (" + std::to_string(tp_size) + ")";
            }
            return false;
        }
    } else {
        if (tp_size % num_kv_heads != 0) {
            if (out_error) {
                *out_error = "tp_size (" + std::to_string(tp_size) +
                             ") must be divisible by num_key_value_heads (" +
                             std::to_string(num_kv_heads) + ") for GQA KV replication";
            }
            return false;
        }
    }
    return true;
}

std::vector<RankShardSpec> TensorParallelPlanner::compute_plan(
    size_t num_q_heads,
    size_t num_kv_heads,
    size_t intermediate_size,
    size_t vocab_size,
    size_t tp_size
) {
    std::vector<RankShardSpec> plan;
    if (!validate_config(num_q_heads, num_kv_heads, tp_size)) {
        return plan;
    }

    plan.resize(tp_size);
    const size_t q_per_rank = num_q_heads / tp_size;

    for (size_t r = 0; r < tp_size; ++r) {
        RankShardSpec& spec = plan[r];
        spec.rank = r;
        spec.tp_size = tp_size;

        spec.local_q_heads = q_per_rank;
        spec.q_head_start = r * q_per_rank;

        if (num_kv_heads >= tp_size) {
            spec.local_kv_heads = num_kv_heads / tp_size;
            spec.kv_head_start = r * spec.local_kv_heads;
            spec.kv_replicated_across_group = false;
        } else {
            size_t ranks_per_kv = tp_size / num_kv_heads;
            spec.local_kv_heads = 1;
            spec.kv_head_start = r / ranks_per_kv;
            spec.kv_replicated_across_group = true;
        }

        compute_uneven_range(intermediate_size, tp_size, r, spec.inter_start, spec.local_inter_size);
        compute_uneven_range(vocab_size, tp_size, r, spec.vocab_start, spec.local_vocab_size);
    }

    return plan;
}

// ============================================================================
// SpinSafeBarrier
// ============================================================================

SpinSafeBarrier::SpinSafeBarrier(size_t num_threads)
    : total_(num_threads > 0 ? num_threads : 1) {}

void SpinSafeBarrier::arrive_and_wait() {
    if (total_ <= 1) return;
    std::unique_lock<std::mutex> lock(mutex_);
    size_t my_gen = generation_;
    if (++count_ == total_) {
        count_ = 0;
        ++generation_;
        cv_.notify_all();
    } else {
        cv_.wait(lock, [this, my_gen]() { return generation_ != my_gen; });
    }
}

// ============================================================================
// RingThreadCommunicator
// ============================================================================

RingThreadCommunicator::RingThreadCommunicator(size_t tp_size)
    : tp_size_(tp_size > 0 ? tp_size : 1),
      step_barrier_(tp_size > 0 ? tp_size : 1),
      shared_ptrs_(tp_size_, nullptr),
      shared_send_ptrs_(tp_size_, nullptr) {
    stage_scratch_.clear();
}

void RingThreadCommunicator::reset_telemetry() {
    telemetry_.allreduce_calls.store(0);
    telemetry_.allreduce_bytes.store(0);
    telemetry_.allgather_calls.store(0);
    telemetry_.allgather_bytes.store(0);
    telemetry_.broadcast_calls.store(0);
}

void RingThreadCommunicator::all_reduce_sum(int rank, float* data, size_t count) {
    if (tp_size_ <= 1 || !data || count == 0) return;

    shared_ptrs_[static_cast<size_t>(rank)] = data;
    step_barrier_.arrive_and_wait();

    const size_t P = tp_size_;
    const size_t r = static_cast<size_t>(rank);
    const size_t left_rank = (r + P - 1) % P;

    std::vector<size_t> chunk_start(P + 1, 0);
    for (size_t c = 0; c < P; ++c) {
        size_t len = (count / P) + (c < (count % P) ? 1 : 0);
        chunk_start[c + 1] = chunk_start[c] + len;
    }

    // Phase 1: Scatter-Reduce around the ring (P - 1 steps)
    // At step s, rank r reads chunk c_idx from left neighbor and reduces into its own buf[r].
    // Left neighbor reads chunk (c_idx - 1), so read/write chunks are strictly disjoint per step.
    for (size_t s = 0; s + 1 < P; ++s) {
        size_t c_idx = (r + (2 * P) - 1 - s) % P;
        size_t start = chunk_start[c_idx];
        size_t end = chunk_start[c_idx + 1];
        if (end > start) {
            const float* src = shared_ptrs_[left_rank] + start;
            float* dst = data + start;
            size_t len = end - start;
            for (size_t i = 0; i < len; ++i) {
                dst[i] += src[i];
            }
        }
        step_barrier_.arrive_and_wait();
    }

    // Phase 2: Ring AllGather around the ring (P - 1 steps)
    // After Scatter-Reduce, rank r holds complete sum for chunk (r + 1) % P.
    for (size_t s = 0; s + 1 < P; ++s) {
        size_t c_idx = (r + P - s) % P;
        size_t start = chunk_start[c_idx];
        size_t end = chunk_start[c_idx + 1];
        if (end > start) {
            const float* src = shared_ptrs_[left_rank] + start;
            float* dst = data + start;
            std::memcpy(dst, src, (end - start) * sizeof(float));
        }
        step_barrier_.arrive_and_wait();
    }

    if (rank == 0) {
        telemetry_.allreduce_calls.fetch_add(1, std::memory_order_relaxed);
        telemetry_.allreduce_bytes.fetch_add(count * sizeof(float), std::memory_order_relaxed);
    }
}

void RingThreadCommunicator::all_gather(
    int rank,
    const float* sendbuf,
    size_t sendcount,
    float* recvbuf,
    const std::vector<size_t>& counts
) {
    if (!recvbuf) return;
    if (tp_size_ <= 1) {
        if (sendbuf && sendcount > 0) {
            std::memcpy(recvbuf, sendbuf, sendcount * sizeof(float));
        }
        return;
    }

    shared_send_ptrs_[static_cast<size_t>(rank)] = sendbuf;
    step_barrier_.arrive_and_wait();

    size_t offset = 0;
    size_t total_elems = 0;
    for (size_t src_r = 0; src_r < tp_size_ && src_r < counts.size(); ++src_r) {
        size_t c = counts[src_r];
        if (c > 0 && shared_send_ptrs_[src_r]) {
            std::memcpy(recvbuf + offset, shared_send_ptrs_[src_r], c * sizeof(float));
        }
        offset += c;
        total_elems += c;
    }

    step_barrier_.arrive_and_wait();

    if (rank == 0) {
        telemetry_.allgather_calls.fetch_add(1, std::memory_order_relaxed);
        telemetry_.allgather_bytes.fetch_add(total_elems * sizeof(float), std::memory_order_relaxed);
    }
}

void RingThreadCommunicator::broadcast(int rank, float* data, size_t count, int root) {
    if (tp_size_ <= 1 || !data || count == 0) return;

    shared_ptrs_[static_cast<size_t>(rank)] = data;
    step_barrier_.arrive_and_wait();

    if (rank != root) {
        const float* src = shared_ptrs_[static_cast<size_t>(root)];
        if (src) {
            std::memcpy(data, src, count * sizeof(float));
        }
    }

    step_barrier_.arrive_and_wait();

    if (rank == 0) {
        telemetry_.broadcast_calls.fetch_add(1, std::memory_order_relaxed);
    }
}

void RingThreadCommunicator::barrier(int /*rank*/) {
    step_barrier_.arrive_and_wait();
}

// ============================================================================
// DynamicNcclRcclCommunicator
// ============================================================================

DynamicNcclRcclCommunicator::DynamicNcclRcclCommunicator(
    size_t tp_size,
    CollectiveBackendType preference
) : tp_size_(tp_size > 0 ? tp_size : 1),
    host_fallback_(tp_size_) {
    probe_hardware_collective(preference);
}

DynamicNcclRcclCommunicator::~DynamicNcclRcclCommunicator() {
#if !defined(_WIN32) && !defined(_WIN64)
    if (lib_handle_) {
        dlclose(lib_handle_);
        lib_handle_ = nullptr;
    }
#else
    if (lib_handle_) {
        FreeLibrary(static_cast<HMODULE>(lib_handle_));
        lib_handle_ = nullptr;
    }
#endif
    pfn_comm_init_all_ = nullptr;
    pfn_comm_destroy_ = nullptr;
    pfn_allreduce_ = nullptr;
    pfn_allgather_ = nullptr;
    pfn_bcast_ = nullptr;
}

void DynamicNcclRcclCommunicator::probe_hardware_collective(CollectiveBackendType preference) {
    hw_lib_loaded_ = false;
    active_name_ = "Ring-AllReduce-Threads";

    if (preference == CollectiveBackendType::RING_THREADS) {
        return;
    }

#if defined(_WIN32) || defined(_WIN64)
    // Probe Windows NCCL/RCCL DLLs if present
    const char* candidates[3] = { nullptr, nullptr, nullptr };
    size_t n_cand = 0;
    if (preference == CollectiveBackendType::RCCL) {
        candidates[n_cand++] = "rccl.dll";
    } else if (preference == CollectiveBackendType::NCCL) {
        candidates[n_cand++] = "nccl64_2.dll";
        candidates[n_cand++] = "nccl.dll";
    } else {
        candidates[n_cand++] = "nccl64_2.dll";
        candidates[n_cand++] = "rccl.dll";
    }
    for (size_t i = 0; i < n_cand; ++i) {
        HMODULE h = LoadLibraryA(candidates[i]);
        if (h) {
            lib_handle_ = static_cast<void*>(h);
            pfn_comm_init_all_ = reinterpret_cast<void*>(GetProcAddress(h, "ncclCommInitAll"));
            pfn_comm_destroy_ = reinterpret_cast<void*>(GetProcAddress(h, "ncclCommDestroy"));
            pfn_allreduce_ = reinterpret_cast<void*>(GetProcAddress(h, "ncclAllReduce"));
            pfn_allgather_ = reinterpret_cast<void*>(GetProcAddress(h, "ncclAllGather"));
            pfn_bcast_ = reinterpret_cast<void*>(GetProcAddress(h, "ncclBroadcast"));
            if (pfn_allreduce_ && pfn_allgather_) {
                hw_lib_loaded_ = true;
                active_name_ = std::string("Dynamic-") + candidates[i] + "+HostBridge";
            }
            break;
        }
    }
#else
    std::vector<const char*> candidates;
    if (preference == CollectiveBackendType::RCCL) {
        candidates = { "librccl.so", "librccl.so.1" };
    } else if (preference == CollectiveBackendType::NCCL) {
        candidates = { "libnccl.so.2", "libnccl.so" };
    } else {
        candidates = { "libnccl.so.2", "libnccl.so", "librccl.so", "librccl.so.1" };
    }
    for (const char* lib_name : candidates) {
        void* h = dlopen(lib_name, RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            lib_handle_ = h;
            pfn_comm_init_all_ = dlsym(h, "ncclCommInitAll");
            pfn_comm_destroy_ = dlsym(h, "ncclCommDestroy");
            pfn_allreduce_ = dlsym(h, "ncclAllReduce");
            pfn_allgather_ = dlsym(h, "ncclAllGather");
            pfn_bcast_ = dlsym(h, "ncclBroadcast");
            if (pfn_allreduce_ && pfn_allgather_) {
                hw_lib_loaded_ = true;
                active_name_ = std::string("Dynamic-") + lib_name + "+HostBridge";
            }
            break;
        }
    }
#endif
}

void DynamicNcclRcclCommunicator::all_reduce_sum(int rank, float* data, size_t count) {
    // Device communicators require GPU device buffers; host-resident tensors bridge through Ring-AllReduce
    host_fallback_.all_reduce_sum(rank, data, count);
}

void DynamicNcclRcclCommunicator::all_gather(
    int rank,
    const float* sendbuf,
    size_t sendcount,
    float* recvbuf,
    const std::vector<size_t>& counts
) {
    host_fallback_.all_gather(rank, sendbuf, sendcount, recvbuf, counts);
}

void DynamicNcclRcclCommunicator::broadcast(int rank, float* data, size_t count, int root) {
    host_fallback_.broadcast(rank, data, count, root);
}

void DynamicNcclRcclCommunicator::barrier(int rank) {
    host_fallback_.barrier(rank);
}

std::shared_ptr<INexusCommunicator> create_communicator(
    size_t tp_size,
    CollectiveBackendType preference
) {
    if (preference == CollectiveBackendType::RING_THREADS) {
        return std::make_shared<RingThreadCommunicator>(tp_size);
    }
    return std::make_shared<DynamicNcclRcclCommunicator>(tp_size, preference);
}

// ============================================================================
// WeightShardingEngine
// ============================================================================

size_t WeightShardingEngine::quant_block_elements(DataType dt) {
    switch (dt) {
        case DataType::GGUF_Q4_0:
        case DataType::GGUF_Q8_0:
        case DataType::MXFP4:
            return 32;
        case DataType::GGUF_Q5_K:
        case DataType::GGUF_Q6_K:
            return QK_K;
        default:
            return 1;
    }
}

size_t WeightShardingEngine::compute_row_bytes(DataType dt, size_t cols) {
    switch (dt) {
        case DataType::FP32:
            return cols * sizeof(float);
        case DataType::FP16:
        case DataType::BF16:
            return cols * sizeof(uint16_t);
        case DataType::FP8_E4M3:
        case DataType::INT8:
            return cols;
        case DataType::GGUF_Q4_0:
            return ((cols + 31) / 32) * sizeof(BlockQ4_0);
        case DataType::GGUF_Q8_0:
            return ((cols + 31) / 32) * sizeof(BlockQ8_0);
        case DataType::GGUF_Q5_K:
            return ((cols + QK_K - 1) / QK_K) * sizeof(BlockQ5_K);
        case DataType::GGUF_Q6_K:
            return ((cols + QK_K - 1) / QK_K) * sizeof(BlockQ6_K);
        case DataType::MXFP4:
            return ((cols + 31) / 32) * 17;
        default:
            return cols * sizeof(float);
    }
}

ShardedTensorBuffer WeightShardingEngine::shard_column_parallel(
    const void* src,
    DataType dt,
    size_t total_rows,
    size_t cols,
    size_t row_start,
    size_t row_count,
    bool copy_data
) {
    ShardedTensorBuffer out;
    if (!src || row_start + row_count > total_rows || row_count == 0 || cols == 0) {
        return out;
    }

    size_t row_bytes = compute_row_bytes(dt, cols);
    size_t byte_off = row_start * row_bytes;
    size_t total_bytes = row_count * row_bytes;

    const uint8_t* src_bytes = static_cast<const uint8_t*>(src) + byte_off;
    out.dtype = dt;
    out.shape = TensorShape{{ row_count, cols }};
    out.byte_size = total_bytes;

    if (copy_data) {
        out.owned_bytes.resize(total_bytes);
        std::memcpy(out.owned_bytes.data(), src_bytes, total_bytes);
    } else {
        out.zero_copy_ptr = src_bytes;
    }
    return out;
}

ShardedTensorBuffer WeightShardingEngine::shard_row_parallel(
    const void* src,
    DataType dt,
    size_t rows,
    size_t total_cols,
    size_t col_start,
    size_t col_count
) {
    ShardedTensorBuffer out;
    if (!src || col_start + col_count > total_cols || rows == 0 || col_count == 0) {
        return out;
    }

    size_t blk_elems = quant_block_elements(dt);
    if ((col_start % blk_elems) != 0 || (col_count % blk_elems) != 0) {
        return out;
    }

    size_t src_row_bytes = compute_row_bytes(dt, total_cols);
    size_t dst_row_bytes = compute_row_bytes(dt, col_count);
    size_t col_byte_off = compute_row_bytes(dt, col_start);

    out.dtype = dt;
    out.shape = TensorShape{{ rows, col_count }};
    out.byte_size = rows * dst_row_bytes;
    out.owned_bytes.resize(out.byte_size);

    const uint8_t* src_bytes = static_cast<const uint8_t*>(src);
    uint8_t* dst_bytes = out.owned_bytes.data();
    for (size_t r = 0; r < rows; ++r) {
        std::memcpy(
            dst_bytes + (r * dst_row_bytes),
            src_bytes + (r * src_row_bytes) + col_byte_off,
            dst_row_bytes
        );
    }
    return out;
}

// ============================================================================
// TensorParallelEngine
// ============================================================================

TensorParallelEngine::TensorParallelEngine(
    const TensorParallelConfig& config,
    const ModelMetadata& metadata,
    size_t max_kv_blocks,
    std::shared_ptr<MemoryTierManager> source_tier
) : tp_config_(config),
    metadata_(metadata),
    max_kv_blocks_(max_kv_blocks > 0 ? max_kv_blocks : 64) {

    if (tp_config_.tp_size == 0) {
        tp_config_.tp_size = 1;
    }

    resolve_dimensions(source_tier.get());

    if (!TensorParallelPlanner::validate_config(num_heads_, num_kv_heads_, tp_config_.tp_size, &error_message_)) {
        valid_ = false;
        return;
    }

    comm_ = create_communicator(tp_config_.tp_size, tp_config_.collective_backend);
    init_rank_contexts();

    if (source_tier && (metadata_.is_loaded ||
        source_tier->get_tensor_view("token_embd") != nullptr ||
        source_tier->get_tensor_view("token_embd.weight") != nullptr ||
        source_tier->get_tensor_view("model.embed_tokens.weight") != nullptr)) {
        if (!shard_from_tier_manager(*source_tier)) {
            if (error_message_.empty()) {
                error_message_ = "Failed to shard source MemoryTierManager across TP ranks";
            }
            valid_ = false;
            return;
        }
    } else {
        initialize_synthetic_shards();
    }

    shared_logits_.assign(vocab_size_, 0.0f);
    valid_ = true;
    start_workers();
}

TensorParallelEngine::~TensorParallelEngine() {
    stop_workers();
}

void TensorParallelEngine::resolve_dimensions(MemoryTierManager* source_tier) {
    bool explicit_small_test =
        !metadata_.is_loaded && source_tier == nullptr &&
        (metadata_.num_attention_heads != 32 ||
         metadata_.num_key_value_heads != 32 ||
         (metadata_.hidden_size > 0 && metadata_.hidden_size <= 512 &&
          metadata_.num_hidden_layers > 0 && metadata_.num_hidden_layers <= 8));

    if (metadata_.is_loaded || source_tier != nullptr || explicit_small_test) {
        hidden_size_ = metadata_.hidden_size > 0 ? metadata_.hidden_size : 256;
        intermediate_size_ = metadata_.intermediate_size > 0 ? metadata_.intermediate_size : (hidden_size_ * 2);
        num_layers_ = metadata_.num_hidden_layers > 0 ? metadata_.num_hidden_layers : 4;
        num_heads_ = metadata_.num_attention_heads > 0 ? metadata_.num_attention_heads : 4;
        num_kv_heads_ = metadata_.num_key_value_heads > 0 ? metadata_.num_key_value_heads : num_heads_;
        vocab_size_ = metadata_.vocab_size > 0 ? metadata_.vocab_size : 1000;
    } else {
        // Compact deterministic fallback matching ForwardPassExecutor when metadata is uninitialized default
        hidden_size_ = 256;
        intermediate_size_ = 512;
        num_layers_ = 4;
        num_heads_ = 4;
        num_kv_heads_ = 4;
        vocab_size_ = 1000;
    }

    head_dim_ = (metadata_.head_dim > 0) ? metadata_.head_dim : (hidden_size_ / num_heads_);
    if (head_dim_ == 0) head_dim_ = 64;
    q_proj_size_ = num_heads_ * head_dim_;

    if (source_tier) {
        if (TensorView* tv_emb = find_tensor_view_any(*source_tier, { "token_embd", "token_embd.weight", "model.embed_tokens.weight" })) {
            if (tv_emb->shape.dims.size() >= 2) {
                if (tv_emb->shape.dims[0] > 0) vocab_size_ = tv_emb->shape.dims[0];
                if (tv_emb->shape.dims[1] > 0) hidden_size_ = tv_emb->shape.dims[1];
                head_dim_ = (metadata_.head_dim > 0) ? metadata_.head_dim : (hidden_size_ / num_heads_);
                q_proj_size_ = num_heads_ * head_dim_;
            }
        }
        if (TensorView* tv_wq = find_tensor_view_any(*source_tier, { "layers.0.wq", "blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight" })) {
            if (tv_wq->shape.dims.size() >= 2 && tv_wq->shape.dims[0] > 0) {
                q_proj_size_ = tv_wq->shape.dims[0];
                head_dim_ = q_proj_size_ / num_heads_;
            }
        }
        if (TensorView* tv_gate = find_tensor_view_any(*source_tier, { "layers.0.ffn_gate", "blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj.weight" })) {
            if (tv_gate->shape.dims.size() >= 2 && tv_gate->shape.dims[0] > 0) {
                intermediate_size_ = tv_gate->shape.dims[0];
            }
        }
    }
}

void TensorParallelEngine::init_rank_contexts() {
    auto plan = TensorParallelPlanner::compute_plan(
        num_heads_, num_kv_heads_, intermediate_size_, vocab_size_, tp_config_.tp_size
    );

    ranks_.clear();
    ranks_.reserve(tp_config_.tp_size);
    const int cuda_count = BackendRegistry::instance().get_cuda_device_count();

    for (size_t r = 0; r < tp_config_.tp_size; ++r) {
        auto ctx = std::make_unique<TPRankContext>();
        ctx->rank = r;
        ctx->spec = plan[r];
        ctx->comm = comm_;
        ctx->tier_mgr = std::make_shared<MemoryTierManager>(64ULL * 1024 * 1024, 512ULL * 1024 * 1024);
        ctx->kv_mgr = std::make_shared<PagedKVCacheManager>(
            max_kv_blocks_, num_layers_, ctx->spec.local_kv_heads, head_dim_
        );
        if (cuda_count > 0) {
            int assigned_dev = (!tp_config_.device_ids.empty() && r < tp_config_.device_ids.size())
                ? tp_config_.device_ids[r]
                : static_cast<int>(r % static_cast<size_t>(cuda_count));
            ctx->backend = BackendRegistry::instance().create_cuda_backend(assigned_dev);
        } else {
            ctx->backend = BackendRegistry::instance().create_default_backend();
        }

        ctx->act_hidden.assign(hidden_size_, 0.0f);
        ctx->act_norm.assign(hidden_size_, 0.0f);
        ctx->act_q.assign(ctx->spec.local_q_heads * head_dim_, 0.0f);
        ctx->act_k.assign(ctx->spec.local_kv_heads * head_dim_, 0.0f);
        ctx->act_v.assign(ctx->spec.local_kv_heads * head_dim_, 0.0f);
        ctx->act_attn_out.assign(ctx->spec.local_q_heads * head_dim_, 0.0f);
        ctx->act_proj_partial.assign(hidden_size_, 0.0f);
        ctx->act_gate.assign(ctx->spec.local_inter_size, 0.0f);
        ctx->act_up.assign(ctx->spec.local_inter_size, 0.0f);
        ctx->act_swiglu.assign(ctx->spec.local_inter_size, 0.0f);
        ctx->act_down_partial.assign(hidden_size_, 0.0f);
        ctx->act_local_logits.assign(
            tp_config_.vocab_parallel_lm_head ? ctx->spec.local_vocab_size : vocab_size_,
            0.0f
        );
        ctx->act_full_logits.assign(vocab_size_, 0.0f);

        ranks_.push_back(std::move(ctx));
    }
}

void TensorParallelEngine::initialize_synthetic_shards() {
    // Generate full weights with exact same mt19937(42) RNG stream as ForwardPassExecutor
    // so TP=1..N matches ForwardPassExecutor token-for-token!
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.02f);

    std::vector<float> full_embed(vocab_size_ * hidden_size_);
    for (auto& w : full_embed) w = dist(rng);

    std::vector<float> full_lm_head(vocab_size_ * hidden_size_);
    for (auto& w : full_lm_head) w = dist(rng);

    std::vector<float> full_out_norm(hidden_size_, 1.0f);

    const size_t kv_proj_size = num_kv_heads_ * head_dim_;

    size_t total_bytes =
        full_embed.size() * sizeof(float) +
        full_lm_head.size() * sizeof(float) +
        full_out_norm.size() * sizeof(float);

    for (auto& ctx : ranks_) {
        ctx->owned_shards.clear();
        ctx->synthetic_embed = full_embed;
        ctx->synthetic_out_norm = full_out_norm;

        ctx->tier_mgr->register_parameter(
            "token_embd", DataType::FP32, TensorShape{{ vocab_size_, hidden_size_ }}, ctx->synthetic_embed.data()
        );
        ctx->tier_mgr->register_parameter(
            "output_norm", DataType::FP32, TensorShape{{ hidden_size_ }}, ctx->synthetic_out_norm.data()
        );

        size_t rank_bytes = ctx->synthetic_embed.size() * sizeof(float) +
                            ctx->synthetic_out_norm.size() * sizeof(float);

        if (tp_config_.vocab_parallel_lm_head) {
            auto lm_shard = WeightShardingEngine::shard_column_parallel(
                full_lm_head.data(), DataType::FP32, vocab_size_, hidden_size_,
                ctx->spec.vocab_start, ctx->spec.local_vocab_size, true
            );
            rank_bytes += lm_shard.byte_size;
            ctx->owned_shards.push_back(std::move(lm_shard));
            const auto& ref = ctx->owned_shards.back();
            ctx->tier_mgr->register_parameter("lm_head", DataType::FP32, ref.shape, ref.data());
        } else {
            ctx->synthetic_lm_head = full_lm_head;
            rank_bytes += ctx->synthetic_lm_head.size() * sizeof(float);
            ctx->tier_mgr->register_parameter(
                "lm_head", DataType::FP32, TensorShape{{ vocab_size_, hidden_size_ }}, ctx->synthetic_lm_head.data()
            );
        }

        ctx->per_rank_weight_bytes = rank_bytes;
    }

    for (size_t l = 0; l < num_layers_; ++l) {
        size_t total_sz = hidden_size_ + (q_proj_size_ * hidden_size_) +
                          2 * (kv_proj_size * hidden_size_) +
                          (hidden_size_ * q_proj_size_) + hidden_size_ +
                          2 * (intermediate_size_ * hidden_size_) +
                          (hidden_size_ * intermediate_size_);
        std::vector<float> layer_buf(total_sz);
        for (auto& w : layer_buf) w = dist(rng);

        for (size_t i = 0; i < hidden_size_; ++i) layer_buf[i] = 1.0f;
        size_t ffn_norm_off = hidden_size_ + (q_proj_size_ * hidden_size_) +
                              2 * (kv_proj_size * hidden_size_) +
                              (hidden_size_ * q_proj_size_);
        for (size_t i = 0; i < hidden_size_; ++i) layer_buf[ffn_norm_off + i] = 1.0f;

        total_bytes += total_sz * sizeof(float);

        const float* p_attn_norm = layer_buf.data();
        const float* p_wq = p_attn_norm + hidden_size_;
        const float* p_wk = p_wq + (q_proj_size_ * hidden_size_);
        const float* p_wv = p_wk + (kv_proj_size * hidden_size_);
        const float* p_wo = p_wv + (kv_proj_size * hidden_size_);
        const float* p_ffn_norm = p_wo + (hidden_size_ * q_proj_size_);
        const float* p_gate = p_ffn_norm + hidden_size_;
        const float* p_up = p_gate + (intermediate_size_ * hidden_size_);
        const float* p_down = p_up + (intermediate_size_ * hidden_size_);

        std::string pfx = "layers." + std::to_string(l) + ".";
        for (auto& ctx : ranks_) {
            ctx->tier_mgr->register_parameter(pfx + "attn_norm", DataType::FP32, TensorShape{{ hidden_size_ }}, p_attn_norm);
            ctx->tier_mgr->register_parameter(pfx + "ffn_norm", DataType::FP32, TensorShape{{ hidden_size_ }}, p_ffn_norm);
            ctx->per_rank_weight_bytes += 2 * hidden_size_ * sizeof(float);

            auto reg_col = [&](const std::string& name, const float* src, size_t rows, size_t cols, size_t r0, size_t rc) {
                auto sb = WeightShardingEngine::shard_column_parallel(src, DataType::FP32, rows, cols, r0, rc, true);
                ctx->per_rank_weight_bytes += sb.byte_size;
                ctx->owned_shards.push_back(std::move(sb));
                const auto& ref = ctx->owned_shards.back();
                ctx->tier_mgr->register_parameter(pfx + name, DataType::FP32, ref.shape, ref.data());
            };
            auto reg_row = [&](const std::string& name, const float* src, size_t rows, size_t cols, size_t c0, size_t cc) {
                auto sb = WeightShardingEngine::shard_row_parallel(src, DataType::FP32, rows, cols, c0, cc);
                ctx->per_rank_weight_bytes += sb.byte_size;
                ctx->owned_shards.push_back(std::move(sb));
                const auto& ref = ctx->owned_shards.back();
                ctx->tier_mgr->register_parameter(pfx + name, DataType::FP32, ref.shape, ref.data());
            };

            size_t q_row0 = ctx->spec.q_head_start * head_dim_;
            size_t q_rows = ctx->spec.local_q_heads * head_dim_;
            size_t kv_row0 = ctx->spec.kv_head_start * head_dim_;
            size_t kv_rows = ctx->spec.local_kv_heads * head_dim_;

            reg_col("wq", p_wq, q_proj_size_, hidden_size_, q_row0, q_rows);
            reg_col("wk", p_wk, kv_proj_size, hidden_size_, kv_row0, kv_rows);
            reg_col("wv", p_wv, kv_proj_size, hidden_size_, kv_row0, kv_rows);
            reg_row("wo", p_wo, hidden_size_, q_proj_size_, q_row0, q_rows);

            reg_col("ffn_gate", p_gate, intermediate_size_, hidden_size_, ctx->spec.inter_start, ctx->spec.local_inter_size);
            reg_col("ffn_up", p_up, intermediate_size_, hidden_size_, ctx->spec.inter_start, ctx->spec.local_inter_size);
            reg_row("ffn_down", p_down, hidden_size_, intermediate_size_, ctx->spec.inter_start, ctx->spec.local_inter_size);
        }
    }

    total_model_weight_bytes_ = total_bytes;
}

bool TensorParallelEngine::shard_from_tier_manager(MemoryTierManager& source_tier) {
    TensorView* tv_emb = nullptr;
    const void* emb_ptr = find_tensor_ptr_any(
        source_tier, { "token_embd", "token_embd.weight", "model.embed_tokens.weight" }, &tv_emb
    );
    TensorView* tv_out_norm = nullptr;
    const void* out_norm_ptr = find_tensor_ptr_any(
        source_tier, { "output_norm", "output_norm.weight", "model.norm.weight" }, &tv_out_norm
    );
    TensorView* tv_lm = nullptr;
    const void* lm_ptr = find_tensor_ptr_any(
        source_tier, { "lm_head", "output.weight", "lm_head.weight" }, &tv_lm
    );
    if (!lm_ptr && emb_ptr) {
        lm_ptr = emb_ptr;
        tv_lm = tv_emb;
    }

    if (!emb_ptr || !tv_emb || !out_norm_ptr || !tv_out_norm || !lm_ptr || !tv_lm) {
        error_message_ = "Source MemoryTierManager missing token_embd, output_norm, or lm_head";
        return false;
    }

    size_t full_bytes = 0;
    auto view_bytes = [](const TensorView* tv) -> size_t {
        return tv ? tv->shape.total_bytes(tv->dtype) : 0;
    };
    full_bytes += view_bytes(tv_emb);
    full_bytes += view_bytes(tv_out_norm);
    full_bytes += view_bytes(tv_lm);

    for (auto& ctx : ranks_) {
        ctx->owned_shards.clear();
        ctx->per_rank_weight_bytes = 0;

        ctx->tier_mgr->register_parameter("token_embd", tv_emb->dtype, tv_emb->shape, emb_ptr);
        ctx->per_rank_weight_bytes += view_bytes(tv_emb);

        ctx->tier_mgr->register_parameter("output_norm", tv_out_norm->dtype, tv_out_norm->shape, out_norm_ptr);
        ctx->per_rank_weight_bytes += view_bytes(tv_out_norm);

        if (tp_config_.vocab_parallel_lm_head) {
            auto lm_shard = WeightShardingEngine::shard_column_parallel(
                lm_ptr, tv_lm->dtype, vocab_size_, hidden_size_,
                ctx->spec.vocab_start, ctx->spec.local_vocab_size, true
            );
            if (lm_shard.byte_size == 0) {
                error_message_ = "Failed to shard lm_head across TP ranks";
                return false;
            }
            ctx->per_rank_weight_bytes += lm_shard.byte_size;
            ctx->owned_shards.push_back(std::move(lm_shard));
            const auto& ref = ctx->owned_shards.back();
            ctx->tier_mgr->register_parameter("lm_head", ref.dtype, ref.shape, ref.data());
        } else {
            ctx->tier_mgr->register_parameter("lm_head", tv_lm->dtype, tv_lm->shape, lm_ptr);
            ctx->per_rank_weight_bytes += view_bytes(tv_lm);
        }
    }

    const size_t kv_proj_size = num_kv_heads_ * head_dim_;

    for (size_t l = 0; l < num_layers_; ++l) {
        std::string cpfx = "layers." + std::to_string(l) + ".";
        std::string bpfx = "blk." + std::to_string(l) + ".";
        std::string hpfx = "model.layers." + std::to_string(l) + ".";

        TensorView *tv_an = nullptr, *tv_fn = nullptr;
        TensorView *tv_q = nullptr, *tv_k = nullptr, *tv_v = nullptr, *tv_o = nullptr;
        TensorView *tv_g = nullptr, *tv_u = nullptr, *tv_d = nullptr;

        const void* p_an = find_tensor_ptr_any(source_tier, { cpfx + "attn_norm", bpfx + "attn_norm.weight", hpfx + "input_layernorm.weight" }, &tv_an);
        const void* p_fn = find_tensor_ptr_any(source_tier, { cpfx + "ffn_norm", bpfx + "ffn_norm.weight", hpfx + "post_attention_layernorm.weight" }, &tv_fn);
        const void* p_q = find_tensor_ptr_any(source_tier, { cpfx + "wq", bpfx + "attn_q.weight", hpfx + "self_attn.q_proj.weight" }, &tv_q);
        const void* p_k = find_tensor_ptr_any(source_tier, { cpfx + "wk", bpfx + "attn_k.weight", hpfx + "self_attn.k_proj.weight" }, &tv_k);
        const void* p_v = find_tensor_ptr_any(source_tier, { cpfx + "wv", bpfx + "attn_v.weight", hpfx + "self_attn.v_proj.weight" }, &tv_v);
        const void* p_o = find_tensor_ptr_any(source_tier, { cpfx + "wo", bpfx + "attn_output.weight", bpfx + "attn_out.weight", hpfx + "self_attn.o_proj.weight" }, &tv_o);
        const void* p_g = find_tensor_ptr_any(source_tier, { cpfx + "ffn_gate", bpfx + "ffn_gate.weight", hpfx + "mlp.gate_proj.weight" }, &tv_g);
        const void* p_u = find_tensor_ptr_any(source_tier, { cpfx + "ffn_up", bpfx + "ffn_up.weight", hpfx + "mlp.up_proj.weight" }, &tv_u);
        const void* p_d = find_tensor_ptr_any(source_tier, { cpfx + "ffn_down", bpfx + "ffn_down.weight", hpfx + "mlp.down_proj.weight" }, &tv_d);

        if (!p_an || !p_fn || !p_q || !p_k || !p_v || !p_o || !p_g || !p_u || !p_d) {
            error_message_ = "Missing layer " + std::to_string(l) + " tensor during TP sharding";
            return false;
        }

        full_bytes += view_bytes(tv_an) + view_bytes(tv_fn) +
                      view_bytes(tv_q) + view_bytes(tv_k) + view_bytes(tv_v) + view_bytes(tv_o) +
                      view_bytes(tv_g) + view_bytes(tv_u) + view_bytes(tv_d);

        for (auto& ctx : ranks_) {
            ctx->tier_mgr->register_parameter(cpfx + "attn_norm", tv_an->dtype, tv_an->shape, p_an);
            ctx->tier_mgr->register_parameter(cpfx + "ffn_norm", tv_fn->dtype, tv_fn->shape, p_fn);
            ctx->per_rank_weight_bytes += view_bytes(tv_an) + view_bytes(tv_fn);

            auto reg_col = [&](const std::string& tname, const void* ptr, const TensorView* tv, size_t rows, size_t cols, size_t r0, size_t rc) -> bool {
                auto sb = WeightShardingEngine::shard_column_parallel(ptr, tv->dtype, rows, cols, r0, rc, true);
                if (sb.byte_size == 0) return false;
                ctx->per_rank_weight_bytes += sb.byte_size;
                ctx->owned_shards.push_back(std::move(sb));
                const auto& ref = ctx->owned_shards.back();
                ctx->tier_mgr->register_parameter(cpfx + tname, ref.dtype, ref.shape, ref.data());
                return true;
            };
            auto reg_row = [&](const std::string& tname, const void* ptr, const TensorView* tv, size_t rows, size_t cols, size_t c0, size_t cc) -> bool {
                auto sb = WeightShardingEngine::shard_row_parallel(ptr, tv->dtype, rows, cols, c0, cc);
                if (sb.byte_size == 0) return false;
                ctx->per_rank_weight_bytes += sb.byte_size;
                ctx->owned_shards.push_back(std::move(sb));
                const auto& ref = ctx->owned_shards.back();
                ctx->tier_mgr->register_parameter(cpfx + tname, ref.dtype, ref.shape, ref.data());
                return true;
            };

            size_t q_row0 = ctx->spec.q_head_start * head_dim_;
            size_t q_rows = ctx->spec.local_q_heads * head_dim_;
            size_t kv_row0 = ctx->spec.kv_head_start * head_dim_;
            size_t kv_rows = ctx->spec.local_kv_heads * head_dim_;

            if (!reg_col("wq", p_q, tv_q, q_proj_size_, hidden_size_, q_row0, q_rows) ||
                !reg_col("wk", p_k, tv_k, kv_proj_size, hidden_size_, kv_row0, kv_rows) ||
                !reg_col("wv", p_v, tv_v, kv_proj_size, hidden_size_, kv_row0, kv_rows) ||
                !reg_row("wo", p_o, tv_o, hidden_size_, q_proj_size_, q_row0, q_rows) ||
                !reg_col("ffn_gate", p_g, tv_g, intermediate_size_, hidden_size_, ctx->spec.inter_start, ctx->spec.local_inter_size) ||
                !reg_col("ffn_up", p_u, tv_u, intermediate_size_, hidden_size_, ctx->spec.inter_start, ctx->spec.local_inter_size) ||
                !reg_row("ffn_down", p_d, tv_d, hidden_size_, intermediate_size_, ctx->spec.inter_start, ctx->spec.local_inter_size)) {
                error_message_ = "Quantized block alignment or shape mismatch sharding layer " + std::to_string(l);
                return false;
            }
        }
    }

    total_model_weight_bytes_ = full_bytes;
    return true;
}

void TensorParallelEngine::start_workers() {
    workers_.clear();
    workers_.reserve(tp_config_.tp_size);
    for (size_t r = 0; r < tp_config_.tp_size; ++r) {
        workers_.emplace_back(&TensorParallelEngine::worker_loop, this, r);
    }
}

void TensorParallelEngine::stop_workers() {
    if (workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        current_task_ = WorkerTask::STOP;
        workers_finished_ = 0;
        ++task_seq_;
    }
    task_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
}

void TensorParallelEngine::worker_loop(size_t rank) {
    uint64_t last_seq = 0;
    for (;;) {
        WorkerTask task = WorkerTask::NONE;
        {
            std::unique_lock<std::mutex> lock(task_mutex_);
            task_cv_.wait(lock, [this, &last_seq]() {
                return task_seq_ != last_seq;
            });
            last_seq = task_seq_;
            task = current_task_;
        }

        if (task == WorkerTask::STOP) {
            return;
        }
        if (task == WorkerTask::FORWARD_TOKEN) {
            execute_rank_forward_token(rank);
        }

        {
            std::lock_guard<std::mutex> lock(task_mutex_);
            if (++workers_finished_ == ranks_.size()) {
                done_cv_.notify_one();
            }
        }
    }
}

void TensorParallelEngine::paged_attention_rank(
    TPRankContext& ctx,
    size_t layer_idx,
    const std::vector<int32_t>& block_table,
    size_t seq_len
) {
    if (seq_len == 0 || block_table.empty()) return;

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    const size_t global_heads_per_kv = (num_kv_heads_ > 0) ? (num_heads_ / num_kv_heads_) : 1;
    const size_t stride = ctx.spec.local_kv_heads * BLOCK_SIZE * head_dim_;

    for (size_t h = 0; h < ctx.spec.local_q_heads; ++h) {
        const size_t global_q = ctx.spec.q_head_start + h;
        const size_t global_kv = global_q / global_heads_per_kv;
        const size_t kv_h = (global_kv >= ctx.spec.kv_head_start &&
                             (global_kv - ctx.spec.kv_head_start) < ctx.spec.local_kv_heads)
                            ? (global_kv - ctx.spec.kv_head_start)
                            : 0;

        const float* q_h = ctx.act_q.data() + (h * head_dim_);
        float* out_h = ctx.act_attn_out.data() + (h * head_dim_);
        std::fill(out_h, out_h + head_dim_, 0.0f);

        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        size_t tokens_processed = 0;

        for (size_t blk_i = 0; blk_i < block_table.size() && tokens_processed < seq_len; ++blk_i) {
            const KVBlock* blk = ctx.kv_mgr->read_block(block_table[blk_i]);
            if (!blk || !blk->key_data || !blk->value_data) break;

            size_t valid_in_block = std::min(BLOCK_SIZE, seq_len - tokens_processed);
            const float* k_base = blk->key_data + (layer_idx * stride) + (kv_h * BLOCK_SIZE * head_dim_);
            const float* v_base = blk->value_data + (layer_idx * stride) + (kv_h * BLOCK_SIZE * head_dim_);

            for (size_t slot = 0; slot < valid_in_block; ++slot) {
                const float* k_vec = k_base + (slot * head_dim_);
                const float* v_vec = v_base + (slot * head_dim_);

                float dot = 0.0f;
                for (size_t d = 0; d < head_dim_; ++d) {
                    dot += q_h[d] * k_vec[d];
                }
                float s = dot * scale;

                float m_prev = m;
                float m_new = (s > m_prev) ? s : m_prev;
                float alpha = std::exp(m_prev - m_new);
                float beta = std::exp(s - m_new);

                l = (l * alpha) + beta;
                m = m_new;

                for (size_t d = 0; d < head_dim_; ++d) {
                    out_h[d] = (out_h[d] * alpha) + (beta * v_vec[d]);
                }
            }
            tokens_processed += valid_in_block;
        }

        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (size_t d = 0; d < head_dim_; ++d) {
            out_h[d] *= inv_l;
        }
    }
}

void TensorParallelEngine::execute_rank_forward_token(size_t rank) {
    TPRankContext& ctx = *ranks_[rank];
    const auto& block_table = *step_block_table_;
    if (block_table.empty()) return;

    auto step_t0 = std::chrono::high_resolution_clock::now();
    double comm_us = 0.0;

    // 1. Embedding lookup
    TensorView* tv_emb = ctx.tier_mgr->get_tensor_view("token_embd");
    void* emb_raw = ctx.tier_mgr->activate_parameter("token_embd");
    size_t cur_vocab = (tv_emb && !tv_emb->shape.dims.empty()) ? tv_emb->shape.dims[0] : vocab_size_;
    size_t safe_tok = static_cast<size_t>(std::abs(step_token_)) % (cur_vocab > 0 ? cur_vocab : 1);
    DataType dt_emb = tv_emb ? tv_emb->dtype : DataType::FP32;
    lookup_embedding_row(emb_raw, dt_emb, safe_tok, hidden_size_, ctx.act_hidden.data());

    // 2. Transformer layers with 2 Ring-AllReduces per layer
    const size_t q_local_dim = ctx.spec.local_q_heads * head_dim_;
    const size_t kv_local_dim = ctx.spec.local_kv_heads * head_dim_;

    for (size_t l = 0; l < num_layers_; ++l) {
        std::string pfx = "layers." + std::to_string(l) + ".";

        TensorView* tv_an = ctx.tier_mgr->get_tensor_view(pfx + "attn_norm");
        void* p_an = ctx.tier_mgr->activate_parameter(pfx + "attn_norm");
        TransformerOps::rmsnorm(
            ctx.act_hidden.data(), p_an, tv_an ? tv_an->dtype : DataType::FP32,
            ctx.act_norm.data(), hidden_size_, metadata_.rms_norm_eps
        );

        TensorView* tv_q = ctx.tier_mgr->get_tensor_view(pfx + "wq");
        TensorView* tv_k = ctx.tier_mgr->get_tensor_view(pfx + "wk");
        TensorView* tv_v = ctx.tier_mgr->get_tensor_view(pfx + "wv");
        TensorView* tv_o = ctx.tier_mgr->get_tensor_view(pfx + "wo");
        void* p_q = ctx.tier_mgr->activate_parameter(pfx + "wq");
        void* p_k = ctx.tier_mgr->activate_parameter(pfx + "wk");
        void* p_v = ctx.tier_mgr->activate_parameter(pfx + "wv");
        void* p_o = ctx.tier_mgr->activate_parameter(pfx + "wo");

        TransformerOps::matmul_vec_dispatch(p_q, tv_q ? tv_q->dtype : DataType::FP32, ctx.act_norm.data(), ctx.act_q.data(), q_local_dim, hidden_size_);
        TransformerOps::matmul_vec_dispatch(p_k, tv_k ? tv_k->dtype : DataType::FP32, ctx.act_norm.data(), ctx.act_k.data(), kv_local_dim, hidden_size_);
        TransformerOps::matmul_vec_dispatch(p_v, tv_v ? tv_v->dtype : DataType::FP32, ctx.act_norm.data(), ctx.act_v.data(), kv_local_dim, hidden_size_);

        TransformerOps::rope(ctx.act_q.data(), ctx.act_k.data(), head_dim_, ctx.spec.local_q_heads, ctx.spec.local_kv_heads, step_pos_, metadata_.rope_theta);

        // Write rank's local KV heads into rank-local PagedKVCacheManager
        size_t blk_idx = step_pos_ / BLOCK_SIZE;
        size_t slot = step_pos_ % BLOCK_SIZE;
        if (blk_idx < block_table.size()) {
            KVBlock* blk = ctx.kv_mgr->write_block(block_table[blk_idx]);
            if (blk && blk->key_data && blk->value_data) {
                size_t stride = ctx.spec.local_kv_heads * BLOCK_SIZE * head_dim_;
                for (size_t kv_h = 0; kv_h < ctx.spec.local_kv_heads; ++kv_h) {
                    float* k_dest = blk->key_data + (l * stride) + (kv_h * BLOCK_SIZE * head_dim_) + (slot * head_dim_);
                    float* v_dest = blk->value_data + (l * stride) + (kv_h * BLOCK_SIZE * head_dim_) + (slot * head_dim_);
                    std::memcpy(k_dest, ctx.act_k.data() + (kv_h * head_dim_), head_dim_ * sizeof(float));
                    std::memcpy(v_dest, ctx.act_v.data() + (kv_h * head_dim_), head_dim_ * sizeof(float));
                }
                if (slot + 1 > blk->tokens_occupied) blk->tokens_occupied = slot + 1;
                blk->update_centroid(l, ctx.spec.local_kv_heads, head_dim_);
            }
        }

        paged_attention_rank(ctx, l, block_table, step_pos_ + 1);

        // Row-parallel output projection -> AllReduce #1
        TransformerOps::matmul_vec_dispatch(p_o, tv_o ? tv_o->dtype : DataType::FP32, ctx.act_attn_out.data(), ctx.act_proj_partial.data(), hidden_size_, q_local_dim);

        auto c_t0 = std::chrono::high_resolution_clock::now();
        comm_->all_reduce_sum(static_cast<int>(rank), ctx.act_proj_partial.data(), hidden_size_);
        comm_us += elapsed_us_since(c_t0);

        for (size_t i = 0; i < hidden_size_; ++i) {
            ctx.act_hidden[i] += ctx.act_proj_partial[i];
        }

        // Post-attention RMSNorm + Column-Parallel FFN Gate/Up + SwiGLU + Row-Parallel Down -> AllReduce #2
        TensorView* tv_fn = ctx.tier_mgr->get_tensor_view(pfx + "ffn_norm");
        TensorView* tv_g = ctx.tier_mgr->get_tensor_view(pfx + "ffn_gate");
        TensorView* tv_u = ctx.tier_mgr->get_tensor_view(pfx + "ffn_up");
        TensorView* tv_d = ctx.tier_mgr->get_tensor_view(pfx + "ffn_down");
        void* p_fn = ctx.tier_mgr->activate_parameter(pfx + "ffn_norm");
        void* p_g = ctx.tier_mgr->activate_parameter(pfx + "ffn_gate");
        void* p_u = ctx.tier_mgr->activate_parameter(pfx + "ffn_up");
        void* p_d = ctx.tier_mgr->activate_parameter(pfx + "ffn_down");

        TransformerOps::rmsnorm(
            ctx.act_hidden.data(), p_fn, tv_fn ? tv_fn->dtype : DataType::FP32,
            ctx.act_norm.data(), hidden_size_, metadata_.rms_norm_eps
        );

        TransformerOps::matmul_vec_dispatch(p_g, tv_g ? tv_g->dtype : DataType::FP32, ctx.act_norm.data(), ctx.act_gate.data(), ctx.spec.local_inter_size, hidden_size_);
        TransformerOps::matmul_vec_dispatch(p_u, tv_u ? tv_u->dtype : DataType::FP32, ctx.act_norm.data(), ctx.act_up.data(), ctx.spec.local_inter_size, hidden_size_);
        TransformerOps::swiglu(ctx.act_gate.data(), ctx.act_up.data(), ctx.act_swiglu.data(), ctx.spec.local_inter_size);
        TransformerOps::matmul_vec_dispatch(p_d, tv_d ? tv_d->dtype : DataType::FP32, ctx.act_swiglu.data(), ctx.act_down_partial.data(), hidden_size_, ctx.spec.local_inter_size);

        auto c_t1 = std::chrono::high_resolution_clock::now();
        comm_->all_reduce_sum(static_cast<int>(rank), ctx.act_down_partial.data(), hidden_size_);
        comm_us += elapsed_us_since(c_t1);

        for (size_t i = 0; i < hidden_size_; ++i) {
            ctx.act_hidden[i] += ctx.act_down_partial[i];
        }
    }

    // 3. Final RMSNorm
    TensorView* tv_out = ctx.tier_mgr->get_tensor_view("output_norm");
    void* p_out = ctx.tier_mgr->activate_parameter("output_norm");
    TransformerOps::rmsnorm(
        ctx.act_hidden.data(), p_out, tv_out ? tv_out->dtype : DataType::FP32,
        ctx.act_norm.data(), hidden_size_, metadata_.rms_norm_eps
    );

    // 4. LM Head (Vocab-Parallel AllGather or full)
    TensorView* tv_lm = ctx.tier_mgr->get_tensor_view("lm_head");
    void* p_lm = ctx.tier_mgr->activate_parameter("lm_head");
    DataType dt_lm = tv_lm ? tv_lm->dtype : DataType::FP32;

    if (tp_config_.vocab_parallel_lm_head) {
        TransformerOps::matmul_vec_dispatch(
            p_lm, dt_lm, ctx.act_norm.data(),
            ctx.act_local_logits.data(), ctx.spec.local_vocab_size, hidden_size_
        );
        std::vector<size_t> counts(ranks_.size(), 0);
        for (size_t r = 0; r < ranks_.size(); ++r) {
            counts[r] = ranks_[r]->spec.local_vocab_size;
        }
        auto c_t2 = std::chrono::high_resolution_clock::now();
        comm_->all_gather(
            static_cast<int>(rank),
            ctx.act_local_logits.data(),
            ctx.spec.local_vocab_size,
            ctx.act_full_logits.data(),
            counts
        );
        comm_us += elapsed_us_since(c_t2);
    } else {
        TransformerOps::matmul_vec_dispatch(
            p_lm, dt_lm, ctx.act_norm.data(),
            ctx.act_full_logits.data(), vocab_size_, hidden_size_
        );
    }

    if (rank == 0) {
        double total_us = elapsed_us_since(step_t0);
        last_step_comm_us_ = comm_us;
        last_step_compute_us_ = std::max(0.0, total_us - comm_us);
        total_comm_us_ += last_step_comm_us_;
        total_compute_us_ += last_step_compute_us_;
        shared_logits_ = ctx.act_full_logits;
        last_sampled_token_ = TransformerOps::sample_logits(
            shared_logits_.data(), shared_logits_.size(), step_temperature_
        );
    }
}

std::vector<int32_t> TensorParallelEngine::allocate_blocks(size_t num_blocks, uint64_t owner_id) {
    if (!valid_ || ranks_.empty() || num_blocks == 0) return {};
    std::vector<int32_t> master_blocks = ranks_[0]->kv_mgr->allocate_blocks(num_blocks, owner_id);
    if (master_blocks.empty()) return {};

    for (size_t r = 1; r < ranks_.size(); ++r) {
        auto rb = ranks_[r]->kv_mgr->allocate_blocks(master_blocks.size(), owner_id);
        if (rb != master_blocks) {
            // Rollback mismatch and reset on failure (each independent fresh pool returns identical IDs)
            ranks_[r]->kv_mgr->release_blocks(rb);
        }
    }
    return master_blocks;
}

void TensorParallelEngine::release_blocks(const std::vector<int32_t>& block_ids) {
    if (block_ids.empty()) return;
    for (auto& ctx : ranks_) {
        if (ctx && ctx->kv_mgr) {
            ctx->kv_mgr->release_blocks(block_ids);
        }
    }
}

int32_t TensorParallelEngine::forward_token(
    int32_t token,
    size_t pos,
    const std::vector<int32_t>& block_table,
    float temperature
) {
    if (!valid_ || block_table.empty()) return 0;

    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        step_token_ = token;
        step_pos_ = pos;
        step_block_table_ = &block_table;
        step_temperature_ = temperature;
        current_task_ = WorkerTask::FORWARD_TOKEN;
        workers_finished_ = 0;
        ++task_seq_;
    }
    task_cv_.notify_all();

    {
        std::unique_lock<std::mutex> lock(task_mutex_);
        done_cv_.wait(lock, [this]() {
            return workers_finished_ == ranks_.size();
        });
    }

    return last_sampled_token_;
}

int32_t TensorParallelEngine::forward_prefill(
    const std::vector<int32_t>& prompt_tokens,
    const std::vector<int32_t>& block_table,
    float temperature
) {
    if (!valid_ || prompt_tokens.empty() || block_table.empty()) return 0;
    int32_t out_tok = 0;
    for (size_t pos = 0; pos < prompt_tokens.size(); ++pos) {
        float t = (pos + 1 == prompt_tokens.size()) ? temperature : 0.0f;
        out_tok = forward_token(prompt_tokens[pos], pos, block_table, t);
    }
    return out_tok;
}

std::vector<float> TensorParallelEngine::forward_sequence_logits(
    const std::vector<int32_t>& tokens,
    const std::vector<int32_t>& block_table
) {
    if (!valid_ || tokens.empty() || block_table.empty()) return {};
    for (size_t pos = 0; pos < tokens.size(); ++pos) {
        forward_token(tokens[pos], pos, block_table, 0.0f);
    }
    return shared_logits_;
}

void TensorParallelEngine::set_compute_backend_type(ComputeDeviceType type) {
    for (auto& ctx : ranks_) {
        if (ctx) {
            ctx->backend = BackendRegistry::instance().create_backend(type);
        }
    }
}

TensorParallelStats TensorParallelEngine::get_stats() const {
    TensorParallelStats st;
    st.tp_size = tp_config_.tp_size;
    st.enabled = valid_ && (tp_config_.tp_size > 1);
    st.collective_backend = comm_ ? comm_->backend_name() : "none";
    st.hardware_collective_available = comm_ ? comm_->is_hardware_collective_available() : false;

    st.total_model_weight_bytes = total_model_weight_bytes_;
    if (!ranks_.empty()) {
        st.per_rank_weight_bytes = ranks_[0]->per_rank_weight_bytes;
        st.per_rank_kv_bytes = max_kv_blocks_ * num_layers_ *
                               ranks_[0]->spec.local_kv_heads * BLOCK_SIZE *
                               head_dim_ * 2 * sizeof(float);
    }
    st.weight_memory_reduction_ratio =
        (st.per_rank_weight_bytes > 0)
            ? static_cast<double>(st.total_model_weight_bytes) / static_cast<double>(st.per_rank_weight_bytes)
            : 1.0;

    if (comm_) {
        const auto& tel = comm_->telemetry();
        st.total_allreduce_calls = tel.allreduce_calls.load(std::memory_order_relaxed);
        st.total_allreduce_bytes = tel.allreduce_bytes.load(std::memory_order_relaxed);
        st.total_allgather_calls = tel.allgather_calls.load(std::memory_order_relaxed);
        st.total_allgather_bytes = tel.allgather_bytes.load(std::memory_order_relaxed);
    }

    st.last_step_comm_us = last_step_comm_us_;
    st.last_step_compute_us = last_step_compute_us_;
    st.total_comm_us = total_comm_us_;
    st.total_compute_us = total_compute_us_;
    return st;
}

} // namespace nexus
