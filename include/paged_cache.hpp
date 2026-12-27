// LOCK ORDER: pool_mutex_ -> radix_mutex_. Never acquire in reverse.
#pragma once

#include "nexus_common.hpp"
#include "quantization.hpp"
#include <unordered_map>
#include <list>
#include <atomic>
#include <iostream>
#include <cassert>

namespace nexus {

constexpr size_t BLOCK_SIZE = 16; // 16 tokens per PagedAttention block

// TriAttention (Paper #7, arXiv:2604.04921) Pre-RoPE Metadata Capture
// Total: 64B + 32B = 96B per (block, layer, head)
// Memory cost note: per 128K-context pool (8192 blocks, 32 layers, 4 heads):
// Total = 8,192 blocks * 32 layers * 4 heads * 96 bytes = 100,663,296 bytes (~96.0 MB)
struct TriAttentionPageMetadata {
    float    token_norms[BLOCK_SIZE] = {0.0f};       // 64B, fp32
    uint16_t center_cosines[BLOCK_SIZE] = {0};       // 32B, fp16 storage
};

struct KVBlock {
    int32_t block_id = -1;
    uint32_t ref_count = 0;
    uint64_t last_accessed_timestamp = 0;
    uint64_t owner_id = 0; // Sequence owner identifier
    
    // Pointers to key and value tensors
    float* key_data = nullptr;
    float* value_data = nullptr;
    size_t tokens_occupied = 0;
    std::vector<float> storage;

    // TurboQuant Compact Storage (Phase 5 Step 4)
    bool is_compact_mode = false;
    bool keep_fp32_k = false;

    // Spin (arXiv:2604.26837) Page-level Key Centroid representation
    // Stored as [num_layers * num_heads * head_dim]
    float* k_centroid = nullptr;
    std::vector<float> centroid_storage;
    bool centroid_valid = false;
    bool eager_block_storage_ = false;

    // TriAttention (Paper #7, arXiv:2604.04921) Pre-RoPE Metadata:
    // Stored per (layer, head), indexed as [layer * num_heads + head]
    std::vector<TriAttentionPageMetadata> tri_meta_;

    // TurboQuant (Paper #3, arXiv:2504.19874) Dual Packed Representation:
    // 0 = FP16 only, 1 = TurboQuant (Step 1c with residual_norm)
    uint8_t kv_quant_version = 0;
    std::vector<uint8_t> turboquant_storage;
    uint8_t* turboquant_data = nullptr;

    KVBlock() = default;
    KVBlock(const KVBlock&) = default;
    KVBlock& operator=(const KVBlock&) = default;
    KVBlock(KVBlock&&) noexcept = default;
    KVBlock& operator=(KVBlock&&) noexcept = default;

    void ensure_storage(size_t num_layers, size_t num_heads, size_t head_dim, bool compact_v_only = false) {
        size_t half_stride = num_layers * num_heads * BLOCK_SIZE * head_dim;
        size_t target_size = compact_v_only ? half_stride : (2 * half_stride);
        if (storage.size() != target_size) {
            storage.resize(target_size, 0.0f);
        }
        if (compact_v_only) {
            key_data = nullptr; // Legal state under compact mode (Step 4)
            value_data = storage.data();
        } else {
            key_data = storage.data();
            value_data = storage.data() + half_stride;
        }
    }

    void ensure_allocated(size_t num_layers, size_t num_heads, size_t head_dim, size_t total_bytes = 0, bool compact_v_only = false) {
        is_compact_mode = compact_v_only;
        size_t c_size = num_layers * num_heads * head_dim;
        if (centroid_storage.size() < c_size) {
            centroid_storage.resize(c_size, 0.0f);
        }
        k_centroid = centroid_storage.data();

        // Allocate TriAttention metadata alongside centroid storage
        // (lazy token buffers must NOT gate metadata; metadata is tiny: 96B * layers * heads)
        size_t meta_size = num_layers * num_heads;
        if (tri_meta_.size() < meta_size) {
            tri_meta_.resize(meta_size);
        }

        if (total_bytes <= 512ULL * 1024 * 1024) {
            eager_block_storage_ = true;   // allocate eagerly
            ensure_storage(num_layers, num_heads, head_dim, compact_v_only);
        } else {
            eager_block_storage_ = false;  // allocate lazily
        }
    }

    size_t get_allocated_bytes() const {
        size_t total = 0;
        total += storage.size() * sizeof(float);
        total += centroid_storage.size() * sizeof(float);
        total += tri_meta_.size() * sizeof(TriAttentionPageMetadata);
        total += turboquant_storage.size();
        return total;
    }

    // Synchronous TurboQuant pre-RoPE key quantization and packed buffer allocation (Step 2)
    bool ensure_quantized_storage(
        size_t layer,
        size_t num_layers,
        size_t num_heads,
        size_t head_dim,
        size_t slot,
        const float* pre_rope_key,
        const TurboQuantConfig* tq_config)
    {
        if (!pre_rope_key || slot >= BLOCK_SIZE) return false;
        if (head_dim != 128 && head_dim != 64) return false;

        // Phase 5 Step 3 Design Decision 3: Shared-block safety invariant (always enforced even when NDEBUG is defined)
        if (ref_count > 1) {
            std::cerr << "Assertion failed: ref_count <= 1 && \"TurboQuant write violated shared-block safety invariant: block is shared (ref_count > 1)\"\n";
            std::abort();
        }

        size_t packed_stride = (head_dim == 128) ? sizeof(TurboQuantTokenVector128) : sizeof(TurboQuantTokenVector64);
        size_t raw_bytes = num_layers * num_heads * BLOCK_SIZE * packed_stride;

        // Issue 1: Pad the final block to 64B and leave the tail unused.
        // If padding exceeds 2% of block size, refuse to pack and fall back to FP16.
        size_t aligned_bytes = (raw_bytes + 63) & ~63ULL;
        size_t padding = aligned_bytes - raw_bytes;
        if (raw_bytes > 0 && (static_cast<double>(padding) / static_cast<double>(raw_bytes)) > 0.02) {
            std::cerr << "[TurboQuant Error] Block padding " << padding << " exceeds 2% of raw size "
                      << raw_bytes << ". Falling back to FP16.\n";
            kv_quant_version = 0;
            return false;
        }

        if (turboquant_storage.size() < aligned_bytes) {
            turboquant_storage.resize(aligned_bytes, 0);
        }
        turboquant_data = turboquant_storage.data();

        // Issue 2: Synchronous key quantization (post-RoPE)
        for (size_t h = 0; h < num_heads; ++h) {
            const float* k_src = pre_rope_key + (h * head_dim);
            const int8_t* signs = (tq_config) ? tq_config->get_signs(layer, h) : nullptr;
            const int8_t* proj_signs = (tq_config) ? tq_config->get_proj_signs(layer, h) : nullptr;

            size_t vec_idx = (layer * num_heads * BLOCK_SIZE) + (h * BLOCK_SIZE) + slot;
            uint8_t* dest_ptr = turboquant_data + (vec_idx * packed_stride);

            if (head_dim == 128) {
                TurboQuantTokenVector128 packed = turboquant_quantize_key_128(k_src, signs, proj_signs);
                std::memcpy(dest_ptr, &packed, sizeof(TurboQuantTokenVector128));
            } else if (head_dim == 64) {
                TurboQuantTokenVector64 packed = turboquant_quantize_key_64(k_src, signs, proj_signs);
                std::memcpy(dest_ptr, &packed, sizeof(TurboQuantTokenVector64));
            }
        }

        // Issue 3: Mark version 1 (Step 1c with residual_norm)
        kv_quant_version = 1;
        return true;
    }

    const uint8_t* get_turboquant_key(size_t layer, size_t head, size_t slot, size_t num_heads, size_t head_dim) const {
        if (kv_quant_version != 1 || turboquant_storage.empty() || !turboquant_data) return nullptr;
        size_t packed_stride = (head_dim == 128) ? sizeof(TurboQuantTokenVector128) : sizeof(TurboQuantTokenVector64);
        size_t vec_idx = (layer * num_heads * BLOCK_SIZE) + (head * BLOCK_SIZE) + slot;
        size_t offset = vec_idx * packed_stride;
        if (offset + packed_stride > turboquant_storage.size()) return nullptr;
        return turboquant_data + offset;
    }

    const TurboQuantTokenVector128* get_turboquant_key_128(size_t layer, size_t head, size_t slot, size_t num_heads) const {
        return reinterpret_cast<const TurboQuantTokenVector128*>(get_turboquant_key(layer, head, slot, num_heads, 128));
    }

    const TurboQuantTokenVector64* get_turboquant_key_64(size_t layer, size_t head, size_t slot, size_t num_heads) const {
        return reinterpret_cast<const TurboQuantTokenVector64*>(get_turboquant_key(layer, head, slot, num_heads, 64));
    }

    void reset() {
        ref_count = 0;
        tokens_occupied = 0;
        last_accessed_timestamp = 0;
        owner_id = 0;
        centroid_valid = false;
        eager_block_storage_ = false;
        kv_quant_version = 0;
        turboquant_storage.clear();
        turboquant_data = nullptr;
        for (auto& m : tri_meta_) {
            std::memset(m.token_norms, 0, sizeof(m.token_norms));
            std::memset(m.center_cosines, 0, sizeof(m.center_cosines));
        }
    }

    // Updates Key centroid for given layer across active tokens in this block
    void update_centroid(size_t layer_idx, size_t num_heads, size_t head_dim) {
        if (!key_data || !k_centroid || tokens_occupied == 0) return;
        size_t stride = num_heads * BLOCK_SIZE * head_dim;
        size_t c_stride = num_heads * head_dim;
        float inv_n = 1.0f / static_cast<float>(tokens_occupied);

        for (size_t h = 0; h < num_heads; ++h) {
            float* c_vec = k_centroid + (layer_idx * c_stride) + (h * head_dim);
            const float* k_base = key_data + (layer_idx * stride) + (h * BLOCK_SIZE * head_dim);

            for (size_t d = 0; d < head_dim; ++d) {
                float sum = 0.0f;
                for (size_t s = 0; s < tokens_occupied; ++s) {
                    sum += k_base[s * head_dim + d];
                }
                c_vec[d] = sum * inv_n;
            }
        }
        centroid_valid = true;
    }
};

// Node in Radix Prefix Cache Tree
struct RadixTreeNode {
    std::vector<int32_t> token_subsequence;
    std::vector<int32_t> allocated_block_ids;
    std::unordered_map<int32_t, std::shared_ptr<RadixTreeNode>> children;
    std::weak_ptr<RadixTreeNode> parent;
    uint64_t last_accessed_time = 0;
    uint32_t match_count = 0;
};

class PagedKVCacheManager;

// RAII Move-only block lease (arXiv:2506.09713 memory safety)
class BlockLease {
public:
    BlockLease() : kv_mgr_(nullptr) {}
    BlockLease(PagedKVCacheManager* kv_mgr, std::vector<int32_t> block_ids);
    ~BlockLease();

    // Move-only semantics
    BlockLease(const BlockLease&) = delete;
    BlockLease& operator=(const BlockLease&) = delete;

    BlockLease(BlockLease&& other) noexcept;
    BlockLease& operator=(BlockLease&& other) noexcept;

    // Releases ownership without freeing (for handing blocks to radix tree or request ownership)
    void commit_to_tree() {
        kv_mgr_ = nullptr;
    }

    const std::vector<int32_t>& ids() const {
        return block_ids_;
    }

    bool empty() const {
        return block_ids_.empty();
    }

    size_t size() const {
        return block_ids_.size();
    }

private:
    PagedKVCacheManager* kv_mgr_ = nullptr;
    std::vector<int32_t> block_ids_;
};

// Block-aligned prefix match result carrying both raw and usable counts explicitly
struct PrefixMatchResult {
    size_t matched_tokens = 0;       // Total tokens matched in the radix tree
    size_t usable_token_count = 0;   // Block-aligned usable token count (full_blocks * BLOCK_SIZE)
    BlockLease lease;
};

class PagedKVCacheManager {
public:
    PagedKVCacheManager(
        size_t max_blocks,
        size_t num_layers,
        size_t num_heads,
        size_t head_dim,
        bool enable_turboquant = false,
        bool keep_fp32_k = false
    );
    ~PagedKVCacheManager();

    // TurboQuant Compact Mode (Phase 5 Step 4)
    void enable_turboquant(bool enable, bool keep_fp32_k = false) {
        turboquant_enabled_ = enable;
        turboquant_keep_fp32_k_ = keep_fp32_k;
    }
    bool is_turboquant_enabled() const { return turboquant_enabled_; }
    bool is_turboquant_keep_fp32_k() const { return turboquant_keep_fp32_k_; }
    bool is_compact_mode() const { return turboquant_enabled_ && !turboquant_keep_fp32_k_; }

    // Allocate physical blocks for a request sequence
    std::vector<int32_t> allocate_blocks(size_t num_blocks_needed, uint64_t sequence_owner_id = 0);
    
    // Increment reference count (shared prefix)
    void retain_block(int32_t block_id);

    // Internal lock-held variants (caller must hold pool_mutex_)
    void retain_block_locked(int32_t block_id);
    void retain_blocks_locked(const std::vector<int32_t>& block_ids);
    void release_blocks_locked(const std::vector<int32_t>& block_ids);

    // Release blocks safely (preventing memory leak bug root cause from arXiv:2506.09713)
    void release_blocks(const std::vector<int32_t>& block_ids);

    // Rollback sequence length in O(1) for speculative decoding rejection (Medusa/EAGLE-2)
    // Releases all blocks strictly beyond new_length back to free pool, validating sequence-owner id (rejects owner_id==0)
    void rollback_sequence(const std::vector<int32_t>& block_table, size_t new_length, uint64_t sequence_owner_id);

    // Radix Tree Prefix Caching
    // Returns matched token count, block-aligned usable token count, and RAII BlockLease
    PrefixMatchResult match_prefix(const std::vector<int32_t>& prompt_tokens);

    // Insert newly generated or computed sequence into Radix Tree
    void insert_prefix(const std::vector<int32_t>& tokens, const std::vector<int32_t>& block_ids);

    // Clear and evict all nodes in the Radix prefix cache
    void clear_prefix_cache();

    // Post-order recursive release of an entire Radix tree subtree (arXiv:2506.09713 leak prevention)
    static void release_subtree(PagedKVCacheManager* mgr, std::shared_ptr<RadixTreeNode>& node);

    // Get block pointer
    KVBlock* get_block(int32_t block_id);

    // Read and Write block accessors for PagedAttention CPU kernel
    KVBlock* read_block(int32_t block_id);
    KVBlock* write_block(int32_t block_id);

    // Memory stats
    size_t get_free_blocks_count() const;
    size_t get_total_blocks_count() const { return max_blocks_; }
    double get_prefix_hit_rate() const;

    size_t get_num_layers() const { return num_layers_; }
    size_t get_num_heads() const { return num_heads_; }
    size_t get_head_dim() const { return head_dim_; }

private:
    size_t max_blocks_;
    size_t num_layers_;
    size_t num_heads_;
    size_t head_dim_;
    size_t block_byte_size_;

    std::vector<KVBlock> block_pool_;
    std::vector<int32_t> free_block_indices_;
    mutable std::mutex pool_mutex_;

    // Radix Tree root
    std::shared_ptr<RadixTreeNode> radix_root_;
    mutable std::mutex radix_mutex_;

    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> total_prefix_hits_{0};

    // TurboQuant pool-level configuration
    bool turboquant_enabled_ = false;
    bool turboquant_keep_fp32_k_ = false;
};

// vAttention (arXiv:2405.04437, manifest id 1, Bucket 1):
// Virtual-memory-backed contiguous KV-cache abstraction with on-demand physical page mapping (Sec. 3).
struct VAttentionConfig {
    bool enabled = false;             // Default-off
    size_t virtual_page_size = 16;    // Tokens per virtual/physical page
    size_t max_virtual_tokens = 4096; // Reserved contiguous virtual span per sequence
};

class VAttentionVirtualMapper {
public:
    explicit VAttentionVirtualMapper(const VAttentionConfig& cfg = VAttentionConfig{});

    // Reserve a contiguous virtual address span for `seq_id` and map initial physical pages.
    bool reserve_sequence(uint64_t seq_id, size_t initial_tokens, PagedKVCacheManager& pool);

    // Grow sequence to `new_total_tokens`, mapping physical pages on demand.
    bool grow_sequence(uint64_t seq_id, size_t new_total_tokens, PagedKVCacheManager& pool);

    // Release all mapped physical pages and virtual reservation for `seq_id`.
    void release_sequence(uint64_t seq_id, PagedKVCacheManager& pool);

    // Translate virtual token index -> physical block ID (-1 if unmapped).
    int32_t resolve_physical_block(uint64_t seq_id, size_t virtual_token_idx) const;

    size_t mapped_page_count(uint64_t seq_id) const;

private:
    VAttentionConfig cfg_;
    std::unordered_map<uint64_t, std::vector<int32_t>> seq_virtual_to_physical_;
};

// PyramidKV (arXiv:2406.02069, manifest id 27, Bucket 1):
// Pyramidal layer-wise KV cache budget allocation (larger in shallow layers, smaller in deep layers, Sec. 3.2).
struct PyramidKVConfig {
    bool enabled = false;      // Default-off
    size_t num_layers = 32;    // Total transformer layers
    size_t base_budget = 64;   // Average tokens/pages per layer
    float beta = 2.0f;         // Pyramid ratio (shallow_budget / deep_budget)
};

std::vector<size_t> compute_pyramid_kv_budgets(const PyramidKVConfig& cfg);

// MiniCache (arXiv:2405.14366, manifest id 11, Bucket 1):
// Depth-dimension KV cache merging via Spherical Linear Interpolation (SLERP, Sec. 3.1).
struct MiniCacheConfig {
    bool enabled = false;  // Default-off
    float t = 0.5f;        // SLERP interpolation factor
};

std::vector<float> minicache_slerp_merge(
    const std::vector<float>& kv_layer_a,
    const std::vector<float>& kv_layer_b,
    const MiniCacheConfig& cfg
);

// Layer-Condensed KV Cache (arXiv:2405.10637, manifest id 24, Bucket 1):
// Condense KV cache storage to `num_condensed_layers` anchor layers (Sec. 3).
struct LayerCondensedKVConfig {
    bool enabled = false;             // Default-off
    size_t num_layers = 32;           // Total transformer layers
    size_t num_condensed_layers = 4;  // Number of layers that materialize KV
};

size_t map_lckv_layer(size_t layer_idx, const LayerCondensedKVConfig& cfg);

// Model Tells You What to Discard / FastGen (arXiv:2310.01801, manifest id 35, Bucket 1):
// Hybrid KV cache compression combining sink, recent window, and heavy-hitter tokens (Sec. 3).
struct FastGenConfig {
    bool enabled = false;        // Default-off
    size_t special_budget = 4;   // Leading sink/special tokens
    size_t recent_budget = 16;   // Trailing recent window tokens
    size_t heavy_budget = 12;    // Top-K middle heavy-hitter tokens
};

std::vector<size_t> fastgen_select_indices(
    const std::vector<float>& attn_scores,
    const FastGenConfig& cfg
);

// KVSharer (arXiv:2410.18517, manifest id 45, Bucket 1):
// Layer-wise dissimilar KV cache sharing (pairs layers with lowest cosine similarity, Sec. 3).
struct KVSharerConfig {
    bool enabled = false;  // Default-off
    size_t max_pairs = 4;  // Maximum dissimilar layer pairs to share
};

std::vector<std::pair<size_t, size_t>> kvsharer_select_dissimilar_pairs(
    const std::vector<std::vector<float>>& layer_kvs,
    const KVSharerConfig& cfg
);

// PyramidInfer (arXiv:2405.12532, manifest id 38, Bucket 1):
// Layer-wise decaying Pivotal Context (PvC) KV compression (Sec. 3).
struct PyramidInferConfig {
    bool enabled = false;       // Default-off
    float decay_ratio = 0.85f;  // Per-layer retention decay r^l
    size_t recent_window = 8;   // Trailing recent tokens always retained
};

std::vector<size_t> pyramidinfer_layer_select(
    size_t layer_idx,
    const std::vector<float>& attn_scores,
    const PyramidInferConfig& cfg
);

// CacheGen (arXiv:2310.07240, manifest id 6, Bucket 1):
// Layer-wise adaptive bitwidth + temporal delta encoding for KV streaming (Sec. 3).
struct CacheGenConfig {
    bool enabled = false;      // Default-off
    int shallow_bits = 8;      // Bitwidth for shallow layers (< num_layers / 2)
    int deep_bits = 4;         // Bitwidth for deep layers
    size_t num_layers = 32;    // Total layers
    size_t anchor_step = 16;   // Anchor interval for delta encoding
};

std::vector<float> cachegen_delta_encode_decode(
    size_t layer_idx,
    const std::vector<float>& kv_seq,
    size_t head_dim,
    const CacheGenConfig& cfg
);

// Eigen Attention (arXiv:2408.05646, manifest id 42, Bucket 1):
// Low-rank orthogonal basis projection for KV cache compression (Sec. 3).
struct EigenAttentionConfig {
    bool enabled = false;  // Default-off
    size_t rank = 4;       // Low-rank subspace dimension r < head_dim
};

std::vector<float> eigen_attention_project(
    const std::vector<float>& vec,
    const std::vector<float>& basis_u,
    size_t head_dim,
    const EigenAttentionConfig& cfg
);

// LayerKV (arXiv:2410.00428, manifest id 20, Bucket 1):
// Layer-wise KV cache offloading & pipelined prefetching (Sec. 3).
struct LayerKVConfig {
    bool enabled = false;        // Default-off
    size_t num_layers = 32;      // Total transformer layers
    size_t max_gpu_layers = 8;   // Maximum layers resident on GPU
};

class LayerKVManager {
public:
    explicit LayerKVManager(const LayerKVConfig& cfg = LayerKVConfig{});

    bool assign_layer(size_t layer_idx, bool prefer_gpu = true);
    bool prefetch_layer(size_t layer_idx);
    bool is_on_gpu(size_t layer_idx) const;
    size_t gpu_layer_count() const;

private:
    LayerKVConfig cfg_;
    std::vector<bool> on_gpu_;
};

// InfiniGen (arXiv:2406.19707, manifest id 16, Bucket 1):
// Speculative partial-channel KV prefetching for offloaded KV caches (Sec. 3).
struct InfiniGenConfig {
    bool enabled = false;        // Default-off
    size_t skew_top_k_dims = 4;  // Number of high-magnitude channels used for speculative scoring
    size_t budget_tokens = 16;   // Number of top tokens to prefetch
};

std::vector<size_t> infinigen_speculative_prefetch(
    const std::vector<float>& q,
    const std::vector<float>& k_cache,
    size_t head_dim,
    const InfiniGenConfig& cfg
);

// KV-CAR (arXiv:2512.06727, manifest id 18, Bucket 1):
// Linear autoencoder compression & reconstruction for KV cache (Sec. 3).
struct KVCARConfig {
    bool enabled = false;    // Default-off
    size_t latent_dim = 4;   // Compressed latent dimension r < head_dim
};

std::vector<float> kvcar_encode(
    const std::vector<float>& kv_vec,
    const std::vector<float>& w_enc,
    size_t head_dim,
    const KVCARConfig& cfg
);

std::vector<float> kvcar_decode(
    const std::vector<float>& latent,
    const std::vector<float>& w_dec,
    size_t head_dim,
    const KVCARConfig& cfg
);

// KVLink (arXiv:2502.16002, manifest id 7, Bucket 1):
// RoPE-repositioned KV cache reuse at arbitrary position offsets (Sec. 3).
struct KVLinkConfig {
    bool enabled = false;        // Default-off
    float rope_base = 10000.0f;  // RoPE theta base
};

std::vector<float> kvlink_reposition_rope_key(
    const std::vector<float>& key_vec,
    int32_t delta_pos,
    const KVLinkConfig& cfg
);

// G-KV (arXiv:2512.00504, manifest id 40, Bucket 1):
// Decoding-time KV cache eviction with global-attention EMA scoring (Sec. 3).
struct GKVConfig {
    bool enabled = false;    // Default-off
    size_t budget = 16;      // Maximum retained tokens
    float ema_alpha = 0.3f;  // EMA smoothing factor
};

class GKVTracker {
public:
    explicit GKVTracker(const GKVConfig& cfg = GKVConfig{});

    void update_step(const std::vector<float>& step_attn);
    std::vector<size_t> select_retained() const;

private:
    GKVConfig cfg_;
    std::vector<float> global_scores_;
};

// WindowKV (arXiv:2503.17922, manifest id 32, Bucket 1):
// Task-adaptive group-wise localized KV window selection (Sec. 3).
struct WindowKVConfig {
    bool enabled = false;        // Default-off
    size_t window_size = 8;      // Contiguous window size per group
};

std::vector<size_t> windowkv_select_window(
    const std::vector<float>& token_scores,
    const WindowKVConfig& cfg
);

// KV Cache is 1 Bit Per Channel / Coupled Quantization (arXiv:2405.03917, manifest id 14, Bucket 1):
// 1-bit per channel coupled group quantization for KV cache (Sec. 3).
struct CoupledQuantConfig {
    bool enabled = false;    // Default-off
    size_t group_size = 4;   // Channels coupled per shared scale
};

std::vector<float> coupled_quantize_1bit_dequant(
    const std::vector<float>& kv_vec,
    const CoupledQuantConfig& cfg
);

// Lossless KV Cache Compression to 2% (arXiv:2410.15252, manifest id 19, Bucket 1):
// Exact sparse-index + deduplicated lossless KV compression & reconstruction (Sec. 3).
struct LosslessKV2PctConfig {
    bool enabled = false;             // Default-off
    float zero_threshold = 1e-6f;     // Magnitude below which entries are treated as exact zero
};

struct LosslessKVCompressed {
    size_t original_len = 0;
    std::vector<size_t> indices;
    std::vector<float> values;
};

LosslessKVCompressed lossless_kv_compress(
    const std::vector<float>& kv_vec,
    const LosslessKV2PctConfig& cfg
);

std::vector<float> lossless_kv_decompress(const LosslessKVCompressed& comp);

// Residual Vector Quantization for KV Cache (arXiv:2410.15704, manifest id 15, Bucket 1):
// Multi-stage residual vector quantization (RVQ) for KV cache compression (Sec. 3).
struct ResidualVQConfig {
    bool enabled = false;  // Default-off
};

std::vector<float> residual_vq_encode_decode(
    const std::vector<float>& kv_vec,
    const std::vector<std::vector<std::vector<float>>>& stage_codebooks,
    const ResidualVQConfig& cfg
);

// CSKV (arXiv:2409.10593, manifest id 33, Bucket 1):
// Channel-wise KV cache shrinking retaining top-energy channels (Sec. 3).
struct CSKVConfig {
    bool enabled = false;       // Default-off
    size_t keep_channels = 4;   // Number of channels retained per token
};

std::vector<float> cskv_shrink_channels(
    const std::vector<float>& kv_seq,
    size_t head_dim,
    const CSKVConfig& cfg
);

// AhaKV (arXiv:2506.03762, manifest id 28, Bucket 1):
// Adaptive holistic attention-driven KV eviction with recency decay (Sec. 3).
struct AhaKVConfig {
    bool enabled = false;       // Default-off
    size_t budget = 16;         // Retained token budget
    float recency_decay = 0.9f; // Exponential recency decay factor
};

std::vector<size_t> ahakv_select_retained(
    const std::vector<float>& attn_scores,
    const AhaKVConfig& cfg
);

// Mell (arXiv:2501.06709, manifest id 12, Bucket 1):
// Multi-GPU KV cache load balancing and migration (Sec. 3).
struct MellConfig {
    bool enabled = false;        // Default-off
    size_t num_gpus = 4;         // Number of GPUs
    size_t blocks_per_gpu = 64;  // KV block capacity per GPU
};

class MellKVBalancer {
public:
    explicit MellKVBalancer(const MellConfig& cfg = MellConfig{});

    // Allocate `num_blocks` on the least-loaded GPU; returns GPU index or -1.
    int allocate_on_least_loaded(size_t num_blocks);

    // Migrate `num_blocks` from `src_gpu` to `dst_gpu` if feasible.
    bool migrate_blocks(size_t src_gpu, size_t dst_gpu, size_t num_blocks);

    size_t used_blocks(size_t gpu_idx) const;

private:
    MellConfig cfg_;
    std::vector<size_t> used_;
};

// MEDA (arXiv:2502.17599, manifest id 41, Bucket 1):
// Dynamic KV cache allocation proportional to layer attention entropy (Sec. 3).
struct MEDAConfig {
    bool enabled = false;        // Default-off
    size_t total_budget = 64;    // Total KV budget across layers
    size_t min_layer_budget = 2; // Minimum floor per layer
};

std::vector<size_t> meda_allocate_layer_budgets(
    const std::vector<float>& layer_entropies,
    const MEDAConfig& cfg
);

// SpindleKV (arXiv:2507.06517, manifest id 36, Bucket 1):
// Spindle-shaped layer-wise KV budget allocation peaking in middle layers (Sec. 3).
struct SpindleKVConfig {
    bool enabled = false;           // Default-off
    size_t num_layers = 32;         // Total layers
    size_t base_budget = 64;        // Average budget per layer
    float spindle_peak_ratio = 1.5f;// Middle-layer peak / endpoint ratio
};

std::vector<size_t> spindlekV_allocate_budgets(const SpindleKVConfig& cfg);

// EVICPRESS (arXiv:2512.14946, manifest id 34, Bucket 1):
// Joint KV-cache compression (bitwidth) and eviction within a bit budget (Sec. 3).
struct EvicPressConfig {
    bool enabled = false;           // Default-off
    size_t memory_budget_bits = 16; // Total bit budget per dim across tokens
};

std::vector<int> evicpress_joint_allocate(
    const std::vector<float>& token_importance,
    const EvicPressConfig& cfg
);

// Sparse Attention across Multiple-context KV Cache (arXiv:2508.11661, manifest id 22, Bucket 1):
// Cross-context sparse KV selection via representative key summaries (Sec. 3).
struct MultiContextSparseConfig {
    bool enabled = false;        // Default-off
    size_t top_k_contexts = 2;   // Number of contexts selected per query
};

std::vector<size_t> select_relevant_contexts(
    const std::vector<float>& q,
    const std::vector<std::vector<float>>& context_key_summaries,
    const MultiContextSparseConfig& cfg
);

// GPU-Accelerated INT8 Quantization for KV Cache (arXiv:2601.04719, manifest id 21, Bucket 1):
// Per-token symmetric INT8 KV cache quantization & dequantization (Sec. 3).
struct Int8KVConfig {
    bool enabled = false;  // Default-off
};

std::vector<float> int8_kv_quantize_dequantize(
    const std::vector<float>& kv_vec,
    const Int8KVConfig& cfg
);

// MetaKV (arXiv:2609.07966, manifest id 44, Bucket 1):
// Adaptive KV cache compression under strict memory-budget constraints (Sec. 3).
struct MetaKVConfig {
    bool enabled = false;             // Default-off
    size_t memory_budget_tokens = 16; // Strict token budget ceiling
    size_t sink_tokens = 2;           // Leading sink tokens always preserved
};

std::vector<size_t> metakv_adaptive_compress(
    const std::vector<float>& attn_scores,
    const MetaKVConfig& cfg
);

// A^3: Attention-Aware Accurate KV Cache Fusion (arXiv:2511.17560, manifest id 10, Bucket 1):
// Attention-weighted KV cache fusion (Sec. 3).
struct A3FusionConfig {
    bool enabled = false;  // Default-off
};

std::vector<float> a3_fuse_kv_pair(
    const std::vector<float>& kv1,
    const std::vector<float>& kv2,
    float attn1,
    float attn2,
    const A3FusionConfig& cfg
);

// Behavior-Preserving KV Cache Compression (arXiv:2610.06479, manifest id 5, Bucket 1):
// KL-bounded KV eviction preserving output attention distribution (Sec. 3).
struct BehaviorPreservingKVConfig {
    bool enabled = false;       // Default-off
    float kl_tolerance = 0.05f; // Max allowed KL(p_full || p_pruned)
};

std::vector<size_t> behavior_preserving_prune(
    const std::vector<float>& attn_probs,
    const BehaviorPreservingKVConfig& cfg
);

// AnTKV (arXiv:2506.19505, manifest id 23, Bucket 1):
// Anchor-token-aware KV quantization (preserves high-norm anchor tokens in FP32, Sec. 3).
struct AnTKVConfig {
    bool enabled = false;          // Default-off
    size_t num_anchor_tokens = 1;  // Number of high-norm anchor tokens kept in FP32
};

std::vector<float> antkv_quantize_with_anchors(
    const std::vector<float>& kv_seq,
    size_t head_dim,
    const AnTKVConfig& cfg
);

// KVReviver (arXiv:2512.17917, manifest id 29, Bucket 1):
// Reversible KV cache compression with sketch-based token reconstruction (Sec. 3).
struct KVReviverConfig {
    bool enabled = false;  // Default-off
    size_t sketch_dim = 4; // Sketch dimension r < head_dim
};

std::vector<float> kvreviver_sketch_and_reconstruct(
    const std::vector<float>& kv_vec,
    const std::vector<float>& sketch_matrix,
    size_t head_dim,
    const KVReviverConfig& cfg
);

// VisCache (arXiv:2608.24063, manifest id 26, Bucket 1):
// Modality-aware visual KV cache pruning preserving all text tokens (Sec. 3).
struct VisCacheConfig {
    bool enabled = false;           // Default-off
    float visual_keep_ratio = 0.25f;// Fraction of visual tokens retained
};

std::vector<size_t> viscache_prune_visual_tokens(
    const std::vector<bool>& is_visual_token,
    const std::vector<float>& attn_scores,
    const VisCacheConfig& cfg
);

// SGD-KV (arXiv:2609.03235, manifest id 25, Bucket 1):
// Summarization-guided KV cache compression (summary vector + exact recent window, Sec. 3).
struct SGDKVConfig {
    bool enabled = false;      // Default-off
    size_t recent_window = 2;  // Recent tokens kept exact
};

std::vector<float> sgdkv_compress_segment(
    const std::vector<float>& kv_seq,
    size_t head_dim,
    const SGDKVConfig& cfg
);

// BanaServe (arXiv:2510.13223, manifest id 4, Bucket 1):
// Unified KV cache load balancing via dynamic migration (Sec. 3).
struct BanaServeConfig {
    bool enabled = false;             // Default-off
    float imbalance_threshold = 0.25f;// Trigger migration when (max-min)/cap > threshold
};

size_t banaserve_compute_migration(
    const std::vector<size_t>& node_used_blocks,
    size_t node_capacity,
    const BanaServeConfig& cfg
);

// SmartGen (arXiv:2607.28150, manifest id 39, Bucket 1):
// Selective KV cache transfer for disaggregated LLM inference (Sec. 3).
struct SmartGenConfig {
    bool enabled = false;        // Default-off
    float transfer_ratio = 0.5f; // Fraction of critical blocks transferred
};

std::vector<size_t> smartgen_select_transfer_blocks(
    const std::vector<float>& block_importance,
    const SmartGenConfig& cfg
);

// Economical Context-Augmented KV Reuse (arXiv:2503.14647, manifest id 37, Bucket 1):
// Selective boundary-token recomputation for concatenated stored KV caches (Sec. 3).
struct EconomicalKVReuseConfig {
    bool enabled = false;               // Default-off
    float recompute_budget_ratio = 0.2f;// Fraction of tokens recomputed
};

std::vector<size_t> select_recompute_boundary_tokens(
    const std::vector<float>& deviation_scores,
    const EconomicalKVReuseConfig& cfg
);

// Bounded-Cache Transformer (arXiv:2411.15785, manifest id 9, Bucket 1):
// Predefined fixed-capacity KV cache ring buffer (Sec. 3).
struct BoundedCacheConfig {
    bool enabled = false;     // Default-off
    size_t max_capacity = 16; // Fixed maximum KV slots
};

class BoundedKVRingBuffer {
public:
    explicit BoundedKVRingBuffer(const BoundedCacheConfig& cfg = BoundedCacheConfig{});

    bool append_token(int32_t token_id);
    size_t size() const { return buffer_.size(); }
    const std::vector<int32_t>& tokens() const { return buffer_; }

private:
    BoundedCacheConfig cfg_;
    std::vector<int32_t> buffer_;
    size_t write_cursor_ = 0;
};

// KV Cache Translation across Heterogeneous Large Language Models (arXiv:2607.28979, manifest id 13, Bucket 1):
// Linear cross-model KV cache projection between heterogeneous head/hidden dimensions.
struct KVCacheTranslationConfig {
    bool enabled = false;  // Default-off
    size_t src_dim = 64;
    size_t dst_dim = 64;
};

std::vector<float> translate_kv_cache_linear(
    const std::vector<float>& src_kv,
    const std::vector<float>& proj_matrix,
    const KVCacheTranslationConfig& cfg
);

// HybridKV: Hybrid KV Cache Compression for Efficient Multimodal Large Language Model Inference
// (arXiv:2604.05887, manifest id 17, Bucket 1): modality-aware hybrid KV retention.
struct HybridKVConfig {
    bool enabled = false;           // Default-off
    float text_keep_ratio = 0.7f;   // Retention ratio for text tokens
    float vision_keep_ratio = 0.3f; // Retention ratio for vision/multimodal tokens
};

std::vector<size_t> hybridkv_select_tokens(
    const std::vector<float>& importance_scores,
    const std::vector<bool>& is_vision_token,
    const HybridKVConfig& cfg
);

// Multi-LoRA and KV Cache Management (arXiv:2505.03756, manifest id 30, Bucket 1):
// Joint GPU memory partitioning between LoRA adapter blocks and KV cache blocks.
struct MultiLoRAKVConfig {
    bool enabled = false;                 // Default-off
    size_t total_gpu_blocks = 128;
    float lora_reservation_ratio = 0.2f;  // Fraction reserved for LoRA weights
};

struct MultiLoRAKVAllocation {
    size_t lora_blocks = 0;
    size_t kv_blocks = 0;
    size_t admitted_requests = 0;
};

MultiLoRAKVAllocation plan_multilora_kv_allocation(
    const std::vector<size_t>& request_kv_demands,
    const MultiLoRAKVConfig& cfg
);

// MPCache: MPC-Friendly KV Cache Eviction for Efficient Private LLM Inference
// (arXiv:2501.06807, manifest id 31, Bucket 1): static-prefix + proxy-score KV eviction.
struct MPCacheConfig {
    bool enabled = false;          // Default-off
    size_t static_prefix_len = 4;  // Always-retained prefix/sink tokens
    float keep_ratio = 0.5f;       // Fraction of post-prefix tokens retained
};

std::vector<size_t> mpcache_select_indices(
    const std::vector<float>& proxy_scores,
    const MPCacheConfig& cfg
);

// Unified AI Gateway: A Framework for Joint Model Routing and KV Cache Management
// (arXiv:2609.06940, manifest id 43, Bucket 1): joint quality/cost/KV-hit route selection.
struct UnifiedGatewayConfig {
    bool enabled = false;         // Default-off
    float cache_hit_bonus = 0.5f; // Bonus for warm KV prefix hit
    float cost_weight = 0.3f;     // Penalty weight on normalized cost
};

int select_gateway_route(
    const std::vector<float>& quality_scores,
    const std::vector<float>& normalized_costs,
    const std::vector<bool>& kv_cache_hits,
    const UnifiedGatewayConfig& cfg
);


// Megatron-LM: Model Parallelism (arXiv:1909.08053, manifest id 184, Bucket 8):
// Column-parallel weight partition: split a hidden dimension across tensor
// parallel ranks as evenly as possible (Sec. 3).
struct MegatronPartitionConfig {
    bool enabled = false;  // Default-off
    size_t tp_size = 2;
};

std::vector<size_t> megatron_column_partition(size_t hidden, const MegatronPartitionConfig& cfg);


// Attention Is All You Need: scaled dot-product attention
// (arXiv:1706.03762, manifest id 185, Bucket 8):
// softmax(QK^T/sqrt(d))V computed row-wise over flat [n x d] matrices (Sec. 3.2.1).
struct ScaledDotProductConfig {
    bool enabled = false;  // Default-off
};

std::vector<float> scaled_dot_product_attention(
    const std::vector<float>& Q,
    const std::vector<float>& K,
    const std::vector<float>& V,
    size_t n,
    size_t d,
    const ScaledDotProductConfig& cfg
);


// FlashAttention for Scalable Vector Architectures (arXiv:2608.18656, manifest id 187, Bucket 8):
// Tiled online-softmax attention over key blocks with running-max rescaling,
// mathematically equivalent to dense softmax attention (Sec. 3).
struct FlashVectorTileConfig {
    bool enabled = false;  // Default-off
    size_t tile_keys = 2;
};

std::vector<float> flashattention_vector_tile(
    const std::vector<float>& q,   // [d]
    const std::vector<float>& K,   // [n x d]
    const std::vector<float>& V,   // [n x d]
    size_t n,
    size_t d,
    const FlashVectorTileConfig& cfg
);


// FLASH-D: FlashAttention with Hidden Softmax Division (arXiv:2505.14201, manifest id 188, Bucket 8):
// Hidden division: normalize by an approximate reciprocal refined with
// Newton iterations instead of a true division (Sec. 3).
struct FlashDConfig {
    bool enabled = false;  // Default-off
    int newton_iters = 3;
};

float flashd_reciprocal_approx(float x, const FlashDConfig& cfg);

std::vector<float> flashd_hidden_normalize(
    const std::vector<float>& partials,
    float denom,
    const FlashDConfig& cfg
);


// SystolicAttention: Fusing FlashAttention in a Systolic Array
// (arXiv:2507.11331, manifest id 189, Bucket 8):
// Wavefront systolic step count for a rows x inner by inner x cols
// multiply-accumulate tile: rows + cols + inner - 2 cycles (Sec. 3).
struct SystolicConfig {
    bool enabled = false;  // Default-off
};

size_t systolic_mac_steps(size_t rows, size_t inner, size_t cols, const SystolicConfig& cfg);

size_t systolic_attention_flops(size_t seq, size_t dim, const SystolicConfig& cfg);


// Representation Shift: Unifying Token Compression with FlashAttention
// (arXiv:2508.00367, manifest id 190, Bucket 8):
// Representation shift: subtracting the row maximum from attention scores
// before exponentiation (the shared core of FA and token compression) (Sec. 3).
struct RepresentationShiftConfig {
    bool enabled = false;  // Default-off
};

std::vector<float> representation_shift(
    const std::vector<float>& scores,
    const RepresentationShiftConfig& cfg
);


// Low-Cost FlashAttention with Fused Exponential and Multiplication
// (arXiv:2505.14314, manifest id 191, Bucket 8):
// Fused exp2 approximation: integer part by bit shift, fractional part by
// a short Taylor polynomial in (x - floor(x)) * ln2 (Sec. 3).
struct FusedExp2Config {
    bool enabled = false;  // Default-off
};

float fused_exp2_approx(float x, const FusedExp2Config& cfg);


// Vectorized FlashAttention with Low-Cost Exponential on RISC-V
// (arXiv:2510.06834, manifest id 192, Bucket 8):
// Schraudolph bit-trick vector exp: reinterpret an integer-linear function
// of x as float bits to approximate e^x over a whole vector (Sec. 3).
struct VectorExpConfig {
    bool enabled = false;  // Default-off
};

std::vector<float> vector_exp_approx(
    const std::vector<float>& x,
    const VectorExpConfig& cfg
);


// Rank-Factorized Implicit Neural Bias (arXiv:2603.06738, manifest id 193, Bucket 8):
// Low-rank factorized projection y = x A B with inner rank r (Sec. 3).
struct RankFactorizedConfig {
    bool enabled = false;  // Default-off
};

std::vector<float> rank_factorized_project(
    const std::vector<float>& x,       // [n x d_in]
    const std::vector<float>& A,       // [d_in x r]
    const std::vector<float>& B,       // [r x d_out]
    size_t n, size_t d_in, size_t r, size_t d_out,
    const RankFactorizedConfig& cfg
);


// H-FA: Hybrid Floating-Point and Logarithmic Attention (arXiv:2511.00295, manifest id 195, Bucket 8):
// Hybrid exp: normal-range scores use fp exp; deep-tail scores use a
// log-domain power-of-two evaluation (Sec. 3).
struct HybridExpConfig {
    bool enabled = false;  // Default-off
    float tail_threshold = -10.0f;
};

float hybrid_exp(float x, const HybridExpConfig& cfg);


// FlashAttention on a Napkin: IO-Awareness (arXiv:2412.03317, manifest id 196, Bucket 8):
// Napkin IO model: tiled FA HBM traffic vs naive materialized-attention
// traffic in bytes (fp32 elements) (Sec. 3).
struct FlashIoConfig {
    bool enabled = false;  // Default-off
    size_t tile_cols = 64;
};

size_t flashattention_io_bytes(size_t seq, size_t dim, const FlashIoConfig& cfg);

size_t naive_attention_io_bytes(size_t seq, size_t dim, const FlashIoConfig& cfg);


// Broken Symmetry in BF16 Attention (arXiv:2609.34272, manifest id 197, Bucket 8):
// BF16 round-to-nearest-even: the asymmetric 8-bit-mantissa rounding that
// breaks gradient symmetry late in training (Sec. 3).
struct Bf16RoundConfig {
    bool enabled = false;  // Default-off
};

float bf16_round_nearest_even(float x, const Bf16RoundConfig& cfg);


// Reorienting the Vector Axis for Long-Vector FlashAttention
// (arXiv:2610.29489, manifest id 199, Bucket 8):
// Tile reorientation: transpose a [rows x cols] tile to [cols x rows] so
// long-vector lanes map to the contiguous axis (Sec. 3).
struct ReorientConfig {
    bool enabled = false;  // Default-off
};

std::vector<float> reorient_tile(
    const std::vector<float>& tile,
    size_t rows,
    size_t cols,
    const ReorientConfig& cfg
);


// From Buffers to Registers: Fine-Grained FlashAttention (arXiv:2602.11016, manifest id 200, Bucket 8):
// Register-blocked tile sizing: maximize tile rows fitting a register
// budget of fp32 accumulators per row (Sec. 3).
struct RegisterBlockConfig {
    bool enabled = false;  // Default-off
    size_t register_budget_floats = 256;
};

size_t register_block_rows(size_t head_dim, const RegisterBlockConfig& cfg);


// Cachemir: Fully Homomorphic Encrypted Inference (arXiv:2602.11470, manifest id 8, Bucket 1):
// Packed homomorphic addition of ciphertexts modulo q (slot-wise), the
// arithmetic substrate of encrypted generative inference (Sec. 3).
struct CachemirConfig {
    bool enabled = false;  // Default-off
    int64_t modulus = 65537;  // Plaintext/ciphertext slot modulus q
};

std::vector<int64_t> cachemir_homomorphic_add(
    const std::vector<int64_t>& a,
    const std::vector<int64_t>& b,
    const CachemirConfig& cfg
);

// ============================================================================
// MFlashKV (MiniMax-AI/MFlashKV):
// 4 KiB Page-Aligned NVMe SSD KV-Cache Offloading & Sparse-Attention Prefetch
// ============================================================================
constexpr size_t MFLASHKV_PAGE_SIZE = 4096;

struct MFlashKVConfig {
    bool enabled = false;
    std::string backing_file_path;   // Empty => 4 KiB-aligned in-memory NVMe simulation pool
    size_t page_size_bytes = MFLASHKV_PAGE_SIZE;
    size_t prefetch_top_k = 16;      // Sparse attention top-K blocks to prefetch ahead
};

struct MFlashKVStats {
    uint64_t offloaded_blocks = 0;
    uint64_t reloaded_blocks = 0;
    uint64_t prefetched_blocks = 0;
    uint64_t bytes_written_aligned = 0;
    uint64_t bytes_read_aligned = 0;
    size_t page_size_bytes = MFLASHKV_PAGE_SIZE;
    size_t active_offloaded_slots = 0;
};

class MFlashKVNvmeTier {
public:
    explicit MFlashKVNvmeTier(const MFlashKVConfig& cfg = {});
    ~MFlashKVNvmeTier();

    MFlashKVNvmeTier(const MFlashKVNvmeTier&) = delete;
    MFlashKVNvmeTier& operator=(const MFlashKVNvmeTier&) = delete;

    // Aligns byte size up to MFLASHKV_PAGE_SIZE (4096 B) for NVMe sector-aligned I/O
    static size_t align_to_page(size_t bytes, size_t page_size = MFLASHKV_PAGE_SIZE);

    // Offload a KVBlock's storage to NVMe (or 4 KiB-aligned backing store)
    bool offload_block(int32_t block_id, const KVBlock& blk);

    // Reload an offloaded KVBlock from NVMe into blk.storage and restore pointers
    bool reload_block(int32_t block_id, KVBlock& blk, size_t num_layers, size_t num_heads, size_t head_dim);

    // Select top-K sparse-attention blocks by importance score and stage them into prefetch cache
    std::vector<int32_t> select_sparse_prefetch_blocks(
        const std::vector<int32_t>& candidate_block_ids,
        const std::vector<float>& importance_scores,
        size_t top_k
    ) const;

    size_t prefetch_sparse_blocks(
        const std::vector<int32_t>& candidate_block_ids,
        const std::vector<float>& importance_scores
    );

    bool is_offloaded(int32_t block_id) const;
    bool is_prefetched(int32_t block_id) const;
    MFlashKVStats get_stats() const;

private:
    struct OffloadSlot {
        uint64_t file_offset = 0;
        size_t raw_floats = 0;
        size_t aligned_bytes = 0;
        size_t tokens_occupied = 0;
        bool compact_mode = false;
        std::vector<uint8_t> mem_fallback; // Used when backing_file_path is empty
    };

    MFlashKVConfig cfg_;
    MFlashKVStats stats_;
    uint64_t next_file_offset_ = 0;
    std::unordered_map<int32_t, OffloadSlot> slots_;
    std::unordered_map<int32_t, std::vector<float>> prefetch_cache_;
    mutable std::mutex mutex_;

#if defined(NEXUS_PLATFORM_WINDOWS)
    void* win_handle_ = nullptr;
#else
    int posix_fd_ = -1;
#endif

    bool write_aligned_slot(OffloadSlot& slot, const uint8_t* aligned_buf, size_t aligned_bytes);
    bool read_aligned_slot(const OffloadSlot& slot, uint8_t* out_aligned_buf, size_t aligned_bytes) const;
};

} // namespace nexus
