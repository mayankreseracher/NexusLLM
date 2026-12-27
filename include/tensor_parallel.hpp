#pragma once

#include "nexus_common.hpp"
#include "memory_tier.hpp"
#include "model_loader.hpp"
#include "paged_cache.hpp"
#include "quantization.hpp"
#include "nexus_backend.hpp"
#include "transformer_ops.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace nexus {

// ============================================================================
// Tensor Parallelism Configuration & Collective Backend Selection
// Implements Megatron-LM column/row parallelism (arXiv:1909.08053) with
// GQA KV-head partitioning/replication and Vocab-Parallel LM Head support.
// ============================================================================

enum class CollectiveBackendType : uint32_t {
    AUTO = 0,
    RING_THREADS = 1,
    NCCL = 2,
    RCCL = 3
};

struct TensorParallelConfig {
    size_t tp_size = 1;
    CollectiveBackendType collective_backend = CollectiveBackendType::AUTO;
    bool vocab_parallel_lm_head = true;
    bool vocab_parallel_embedding = false;
    bool pin_worker_backends = true;
    std::vector<int> device_ids;  // optional device assignment per rank
};

struct RankShardSpec {
    size_t rank = 0;
    size_t tp_size = 1;

    // Attention Q/K/V head ranges (global coordinates)
    size_t q_head_start = 0;
    size_t local_q_heads = 0;
    size_t kv_head_start = 0;
    size_t local_kv_heads = 0;
    bool kv_replicated_across_group = false;

    // FFN intermediate shard range [inter_start, inter_start + local_inter_size)
    size_t inter_start = 0;
    size_t local_inter_size = 0;

    // Vocab shard range [vocab_start, vocab_start + local_vocab_size)
    size_t vocab_start = 0;
    size_t local_vocab_size = 0;
};

struct TensorParallelStats {
    size_t tp_size = 1;
    bool enabled = false;
    std::string collective_backend = "none";
    bool hardware_collective_available = false;

    size_t total_model_weight_bytes = 0;
    size_t per_rank_weight_bytes = 0;
    size_t per_rank_kv_bytes = 0;
    double weight_memory_reduction_ratio = 1.0;

    uint64_t total_allreduce_calls = 0;
    uint64_t total_allreduce_bytes = 0;
    uint64_t total_allgather_calls = 0;
    uint64_t total_allgather_bytes = 0;

    double last_step_comm_us = 0.0;
    double last_step_compute_us = 0.0;
    double total_comm_us = 0.0;
    double total_compute_us = 0.0;
};

// ============================================================================
// Tensor Parallel Partition Planner (GQA-aware + uneven FFN/Vocab support)
// ============================================================================

class TensorParallelPlanner {
public:
    static bool validate_config(
        size_t num_q_heads,
        size_t num_kv_heads,
        size_t tp_size,
        std::string* out_error = nullptr
    );

    static std::vector<RankShardSpec> compute_plan(
        size_t num_q_heads,
        size_t num_kv_heads,
        size_t intermediate_size,
        size_t vocab_size,
        size_t tp_size
    );
};

// ============================================================================
// Collective Communication Interface & Backends
// ============================================================================

struct CollectiveTelemetry {
    std::atomic<uint64_t> allreduce_calls{0};
    std::atomic<uint64_t> allreduce_bytes{0};
    std::atomic<uint64_t> allgather_calls{0};
    std::atomic<uint64_t> allgather_bytes{0};
    std::atomic<uint64_t> broadcast_calls{0};
};

class INexusCommunicator {
public:
    virtual ~INexusCommunicator() = default;

    virtual size_t world_size() const = 0;
    virtual const char* backend_name() const = 0;
    virtual bool is_hardware_collective_available() const = 0;

    // Sum-reduction in-place: every rank leaves with identical elementwise sum across ranks
    virtual void all_reduce_sum(int rank, float* data, size_t count) = 0;

    // Variable-length gather across all ranks into recvbuf (sized sum(counts))
    virtual void all_gather(
        int rank,
        const float* sendbuf,
        size_t sendcount,
        float* recvbuf,
        const std::vector<size_t>& counts
    ) = 0;

    // Broadcast from root rank to all ranks
    virtual void broadcast(int rank, float* data, size_t count, int root = 0) = 0;

    // Full rank barrier
    virtual void barrier(int rank) = 0;

    virtual const CollectiveTelemetry& telemetry() const = 0;
    virtual void reset_telemetry() = 0;
};

// Generation-counter reusable barrier across persistent worker threads
class SpinSafeBarrier {
public:
    explicit SpinSafeBarrier(size_t num_threads);
    void arrive_and_wait();

private:
    size_t total_;
    size_t count_ = 0;
    size_t generation_ = 0;
    std::mutex mutex_;
    std::condition_variable cv_;
};

// Bandwidth-optimal Ring-AllReduce (Scatter-Reduce + AllGather phases) +
// direct binomial fallback for small counts across persistent worker threads.
class RingThreadCommunicator : public INexusCommunicator {
public:
    explicit RingThreadCommunicator(size_t tp_size);
    ~RingThreadCommunicator() override = default;

    size_t world_size() const override { return tp_size_; }
    const char* backend_name() const override { return "Ring-AllReduce-Threads"; }
    bool is_hardware_collective_available() const override { return false; }

    void all_reduce_sum(int rank, float* data, size_t count) override;
    void all_gather(
        int rank,
        const float* sendbuf,
        size_t sendcount,
        float* recvbuf,
        const std::vector<size_t>& counts
    ) override;
    void broadcast(int rank, float* data, size_t count, int root = 0) override;
    void barrier(int rank) override;

    const CollectiveTelemetry& telemetry() const override { return telemetry_; }
    void reset_telemetry() override;

private:
    size_t tp_size_;
    SpinSafeBarrier step_barrier_;
    std::vector<float*> shared_ptrs_;
    std::vector<const float*> shared_send_ptrs_;
    std::vector<float> stage_scratch_;  // Staging buffer for scatter-reduce chunks
    CollectiveTelemetry telemetry_;
};

// Dynamic NCCL / RCCL Collective Adapter (probes libnccl.so.2 / librccl.so at runtime).
// When multi-GPU NCCL/RCCL runtime libraries & device communicators are unavailable on
// the current host, transparently bridges collectives through RingThreadCommunicator.
class DynamicNcclRcclCommunicator : public INexusCommunicator {
public:
    DynamicNcclRcclCommunicator(size_t tp_size, CollectiveBackendType preference);
    ~DynamicNcclRcclCommunicator() override;

    size_t world_size() const override { return tp_size_; }
    const char* backend_name() const override { return active_name_.c_str(); }
    bool is_hardware_collective_available() const override { return hw_lib_loaded_; }

    void all_reduce_sum(int rank, float* data, size_t count) override;
    void all_gather(
        int rank,
        const float* sendbuf,
        size_t sendcount,
        float* recvbuf,
        const std::vector<size_t>& counts
    ) override;
    void broadcast(int rank, float* data, size_t count, int root = 0) override;
    void barrier(int rank) override;

    const CollectiveTelemetry& telemetry() const override { return host_fallback_.telemetry(); }
    void reset_telemetry() override { host_fallback_.reset_telemetry(); }

private:
    size_t tp_size_;
    bool hw_lib_loaded_ = false;
    void* lib_handle_ = nullptr;
    void* pfn_comm_init_all_ = nullptr;
    void* pfn_comm_destroy_ = nullptr;
    void* pfn_allreduce_ = nullptr;
    void* pfn_allgather_ = nullptr;
    void* pfn_bcast_ = nullptr;
    std::string active_name_ = "Ring-AllReduce-Threads";
    RingThreadCommunicator host_fallback_;

    void probe_hardware_collective(CollectiveBackendType preference);
};

std::shared_ptr<INexusCommunicator> create_communicator(
    size_t tp_size,
    CollectiveBackendType preference
);

// ============================================================================
// Quantization-Aware Weight Sharding Utilities
// ============================================================================

struct ShardedTensorBuffer {
    DataType dtype = DataType::FP32;
    TensorShape shape;
    const void* zero_copy_ptr = nullptr;  // Set when referencing source slice directly
    std::vector<uint8_t> owned_bytes;     // Set when Row-Parallel slice copies sub-columns
    size_t byte_size = 0;

    const void* data() const {
        return zero_copy_ptr ? zero_copy_ptr : (owned_bytes.empty() ? nullptr : owned_bytes.data());
    }
};

class WeightShardingEngine {
public:
    static size_t compute_row_bytes(DataType dt, size_t cols);
    static size_t quant_block_elements(DataType dt);

    // Column-Parallel slice along rows [row_start, row_start + row_count) of [total_rows, cols]
    static ShardedTensorBuffer shard_column_parallel(
        const void* src,
        DataType dt,
        size_t total_rows,
        size_t cols,
        size_t row_start,
        size_t row_count,
        bool copy_data = false
    );

    // Row-Parallel slice along cols [col_start, col_start + col_count) of [rows, total_cols]
    static ShardedTensorBuffer shard_row_parallel(
        const void* src,
        DataType dt,
        size_t rows,
        size_t total_cols,
        size_t col_start,
        size_t col_count
    );
};

// ============================================================================
// Per-Rank Shard State (Independent Tiered Memory + Local KV Cache + Compute)
// ============================================================================

struct TPRankContext {
    size_t rank = 0;
    RankShardSpec spec;

    std::shared_ptr<MemoryTierManager> tier_mgr;
    std::shared_ptr<PagedKVCacheManager> kv_mgr;
    std::shared_ptr<INexusComputeBackend> backend;
    std::shared_ptr<INexusCommunicator> comm;

    // Owned shard buffers created during row-parallel / synthetic initialization
    std::vector<ShardedTensorBuffer> owned_shards;
    std::vector<float> synthetic_embed;
    std::vector<float> synthetic_lm_head;
    std::vector<float> synthetic_out_norm;
    std::vector<std::vector<float>> synthetic_layers;

    // Forward pass scratch workspaces (scoped to local rank dimensions)
    std::vector<float> act_hidden;
    std::vector<float> act_norm;
    std::vector<float> act_q;
    std::vector<float> act_k;
    std::vector<float> act_v;
    std::vector<float> act_attn_out;
    std::vector<float> act_proj_partial;
    std::vector<float> act_gate;
    std::vector<float> act_up;
    std::vector<float> act_swiglu;
    std::vector<float> act_down_partial;
    std::vector<float> act_local_logits;
    std::vector<float> act_full_logits;

    size_t per_rank_weight_bytes = 0;
};

// ============================================================================
// Multi-GPU / Multi-Worker Tensor Parallel Execution Engine
// ============================================================================

class TensorParallelEngine {
public:
    TensorParallelEngine(
        const TensorParallelConfig& tp_config,
        const ModelMetadata& metadata,
        size_t max_kv_blocks = 1024,
        std::shared_ptr<MemoryTierManager> source_tier_mgr = nullptr
    );
    ~TensorParallelEngine();

    TensorParallelEngine(const TensorParallelEngine&) = delete;
    TensorParallelEngine& operator=(const TensorParallelEngine&) = delete;

    bool is_valid() const { return valid_; }
    const std::string& last_error() const { return error_message_; }

    // Re-shard weights from an external loaded MemoryTierManager (GGUF / SafeTensors / synthetic)
    bool shard_from_tier_manager(MemoryTierManager& source_tier);

    // Coordinate block allocation/release consistently across all ranks' local KV caches
    std::vector<int32_t> allocate_blocks(size_t num_blocks, uint64_t owner_id = 0);
    void release_blocks(const std::vector<int32_t>& block_ids);

    // Execute a single token across all TP ranks concurrently (2 AllReduces/layer + optional AllGather)
    int32_t forward_token(
        int32_t token,
        size_t pos,
        const std::vector<int32_t>& block_table,
        float temperature = 0.0f
    );

    // Prefill token sequence across all TP ranks and return next generated token
    int32_t forward_prefill(
        const std::vector<int32_t>& prompt_tokens,
        const std::vector<int32_t>& block_table,
        float temperature = 0.0f
    );

    // Forward evaluate token sequence and return final token logits (mirrors TransformerEngine)
    std::vector<float> forward_sequence_logits(
        const std::vector<int32_t>& tokens,
        const std::vector<int32_t>& block_table
    );

    // Propagate backend selection to all rank workers
    void set_compute_backend_type(ComputeDeviceType type);

    const std::vector<float>& last_logits() const { return shared_logits_; }
    size_t get_vocab_size() const { return vocab_size_; }
    const TensorParallelConfig& config() const { return tp_config_; }
    const ModelMetadata& metadata() const { return metadata_; }
    TensorParallelStats get_stats() const;
    size_t rank_count() const { return ranks_.size(); }
    const TPRankContext& rank_context(size_t r) const { return *ranks_.at(r); }

private:
    enum class WorkerTask {
        NONE = 0,
        FORWARD_TOKEN = 1,
        STOP = 2
    };

    TensorParallelConfig tp_config_;
    ModelMetadata metadata_;
    size_t max_kv_blocks_ = 1024;

    // Resolved model geometry
    size_t hidden_size_ = 256;
    size_t q_proj_size_ = 256;
    size_t intermediate_size_ = 512;
    size_t num_layers_ = 4;
    size_t num_heads_ = 4;
    size_t num_kv_heads_ = 4;
    size_t head_dim_ = 64;
    size_t vocab_size_ = 1000;

    bool valid_ = false;
    std::string error_message_;

    std::shared_ptr<INexusCommunicator> comm_;
    std::vector<std::unique_ptr<TPRankContext>> ranks_;
    std::vector<float> shared_logits_;
    int32_t last_sampled_token_ = 0;

    // Telemetry
    size_t total_model_weight_bytes_ = 0;
    double last_step_comm_us_ = 0.0;
    double last_step_compute_us_ = 0.0;
    double total_comm_us_ = 0.0;
    double total_compute_us_ = 0.0;

    // Persistent worker pool state (1 worker thread per rank for zero per-token spawn cost)
    std::vector<std::thread> workers_;
    std::mutex task_mutex_;
    std::condition_variable task_cv_;
    std::condition_variable done_cv_;
    WorkerTask current_task_ = WorkerTask::NONE;
    uint64_t task_seq_ = 0;
    size_t workers_finished_ = 0;

    // Active token arguments read by workers
    int32_t step_token_ = 0;
    size_t step_pos_ = 0;
    const std::vector<int32_t>* step_block_table_ = nullptr;
    float step_temperature_ = 0.0f;

    void resolve_dimensions(MemoryTierManager* source_tier);
    void init_rank_contexts();
    void initialize_synthetic_shards();
    void start_workers();
    void stop_workers();
    void worker_loop(size_t rank);
    void execute_rank_forward_token(size_t rank);
    void paged_attention_rank(
        TPRankContext& ctx,
        size_t layer_idx,
        const std::vector<int32_t>& block_table,
        size_t seq_len
    );
};

} // namespace nexus
