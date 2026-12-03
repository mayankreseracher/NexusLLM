#pragma once

#include "nexus_common.hpp"
#include "memory_tier.hpp"
#include <fstream>
#include <map>
#include <string_view>

namespace nexus {

struct ModelMetadata {
    std::string architecture = "llama";
    uint32_t vocab_size = 32000;
    uint32_t hidden_size = 4096;
    uint32_t intermediate_size = 11008;
    uint32_t num_hidden_layers = 32;
    uint32_t num_attention_heads = 32;
    uint32_t num_key_value_heads = 32;
    uint32_t max_position_embeddings = 4096;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool is_moe = false;
    uint32_t num_experts = 0;
    uint32_t num_experts_per_tok = 0;
    bool is_loaded = false;
    std::map<std::string, std::string> custom_attributes;
};

// Zero-copy view into mmap'd GGUF tokenizer metadata.
// All string_view entries and raw pointers remain valid ONLY while the owning
// UniversalModelLoader holds the mapped file (cleared on unmap_file()).
struct GgufVocabView {
    std::string tokenizer_model;
    std::string tokenizer_pre;
    std::vector<std::string_view> tokens;
    const uint8_t* token_types_raw = nullptr;
    size_t token_types_count = 0;
    uint32_t token_type_elem_size = 4;
    int32_t bos_token_id = -1;
    int32_t eos_token_id = -1;
    int32_t padding_token_id = -1;
    bool is_mapped = false;

    void clear() {
        tokenizer_model.clear();
        tokenizer_pre.clear();
        tokens.clear();
        token_types_raw = nullptr;
        token_types_count = 0;
        token_type_elem_size = 4;
        bos_token_id = -1;
        eos_token_id = -1;
        padding_token_id = -1;
        is_mapped = false;
    }
};

class UniversalModelLoader {
public:
    UniversalModelLoader(std::shared_ptr<MemoryTierManager> tier_mgr);
    ~UniversalModelLoader();

    // Auto-detect format from file extension and header inspection
    NexusStatus load_model(const std::string& model_path);

    // Format specific parsers
    NexusStatus load_safetensors(const std::string& filepath);
    NexusStatus load_gguf(const std::string& filepath);
    NexusStatus load_pytorch_bin(const std::string& filepath);
    NexusStatus load_onnx(const std::string& filepath);

    const ModelMetadata& get_metadata() const { return metadata_; }
    const GgufVocabView& get_vocab_view() const { return vocab_view_; }
    ModelFormat get_detected_format() const { return detected_format_; }
    size_t get_loaded_tensor_count() const { return loaded_tensors_.size(); }

private:
    std::shared_ptr<MemoryTierManager> tier_mgr_;
    ModelMetadata metadata_;
    GgufVocabView vocab_view_;
    ModelFormat detected_format_ = ModelFormat::SAFETENSORS;
    std::vector<std::string> loaded_tensors_;

    void* mmap_base_ = nullptr;
    size_t mmap_size_ = 0;
#if defined(NEXUS_PLATFORM_WINDOWS)
    void* win_file_handle_ = nullptr;
    void* win_map_handle_ = nullptr;
#else
    int posix_fd_ = -1;
#endif

    void unmap_file();
    void register_aliases(const std::string& name, DataType dt, const TensorShape& shape, const void* ptr);
};

} // namespace nexus
