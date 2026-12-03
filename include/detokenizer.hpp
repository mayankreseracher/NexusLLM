#pragma once

#include "model_loader.hpp"
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace nexus {

// Lookup-only detokenizer operating over mmap'd GGUF tokenizer.ggml.tokens.
// Requires the owning UniversalModelLoader to remain mapped while active.
class GgufDetokenizer {
public:
    enum class TokenType : int32_t {
        NORMAL       = 1,
        UNKNOWN      = 2,
        CONTROL      = 3,
        USER_DEFINED = 4,
        UNUSED       = 5,
        BYTE         = 6
    };

    GgufDetokenizer() = default;
    explicit GgufDetokenizer(const GgufVocabView& vocab);
    explicit GgufDetokenizer(const UniversalModelLoader& loader);

    // Attach to an already-loaded GGUF vocab view or loader.
    bool load(const GgufVocabView& vocab);
    bool load(const UniversalModelLoader& loader);

    bool is_ready() const { return vocab_ != nullptr && !vocab_->tokens.empty(); }
    size_t vocab_size() const { return vocab_ ? vocab_->tokens.size() : 0; }
    const std::string& tokenizer_model() const { return tokenizer_model_; }

    // Return raw string slice directly from mmap'd tokenizer.ggml.tokens.
    std::string_view raw_piece(int32_t token_id) const;

    // Return GGUF tokenizer.ggml.token_type entry (defaults to NORMAL=1 if absent).
    int32_t token_type(int32_t token_id) const;

    // Lookup-only detokenization for one token ID (byte-fallback tokens rendered <0xNN>).
    std::string decode_token(int32_t token_id) const;

    // Lookup-only detokenization across a sequence of token IDs without BPE merge logic.
    std::string decode(const std::vector<int32_t>& token_ids) const;

    // Decoding primitives exposed for verification of byte-fallback and GPT-2 mapping rules.
    static bool try_parse_hex_byte_token(std::string_view piece, uint8_t& out_byte);
    static std::string format_hex_byte(uint8_t b);
    static std::string decode_gpt2_piece_to_raw_bytes(std::string_view utf8_piece);
    static std::string replace_sentencepiece_space(std::string_view utf8_piece);
    static std::string render_utf8_with_byte_fallback(std::string_view raw_bytes);

private:
    const GgufVocabView* vocab_ = nullptr;
    std::string tokenizer_model_;
};

} // namespace nexus
