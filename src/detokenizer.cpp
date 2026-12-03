#include "detokenizer.hpp"
#include <array>
#include <cstring>

namespace nexus {

namespace {

// Inverse table matching OpenAI GPT-2 bytes_to_unicode():
// Printable ASCII/Latin-1 bytes stay at identity; remaining 68 bytes shift to U+0100..U+0143.
const std::array<int16_t, 512>& gpt2_unicode_to_byte_lut() {
    static const std::array<int16_t, 512> lut = []() {
        std::array<int16_t, 512> table{};
        table.fill(-1);
        auto is_direct = [](uint32_t b) -> bool {
            return (b >= 0x21 && b <= 0x7E) ||
                   (b >= 0xA1 && b <= 0xAC) ||
                   (b >= 0xAE && b <= 0xFF);
        };
        uint32_t next_shifted = 256;
        for (uint32_t b = 0; b < 256; ++b) {
            if (is_direct(b)) {
                table[b] = static_cast<int16_t>(b);
            } else {
                table[next_shifted++] = static_cast<int16_t>(b);
            }
        }
        return table;
    }();
    return lut;
}

inline bool is_utf8_cont(uint8_t b) {
    return (b & 0xC0) == 0x80;
}

// Validate a single UTF-8 sequence starting at s[pos]; returns byte length (1..4) or 0 if invalid.
size_t valid_utf8_seq_len(std::string_view s, size_t pos, uint32_t& out_cp) {
    const size_t n = s.size();
    if (pos >= n) return 0;

    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80) {
        out_cp = b0;
        return 1;
    }
    if ((b0 & 0xE0) == 0xC0) {
        if (b0 < 0xC2 || pos + 1 >= n) return 0; // Reject overlong C0/C1
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if (!is_utf8_cont(b1)) return 0;
        out_cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F);
        return 2;
    }
    if ((b0 & 0xF0) == 0xE0) {
        if (pos + 2 >= n) return 0;
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if (!is_utf8_cont(b1) || !is_utf8_cont(b2)) return 0;
        if (b0 == 0xE0 && b1 < 0xA0) return 0; // Overlong
        if (b0 == 0xED && b1 > 0x9F) return 0; // UTF-16 surrogate range U+D800..U+DFFF
        out_cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
        return 3;
    }
    if ((b0 & 0xF8) == 0xF0) {
        if (b0 > 0xF4 || pos + 3 >= n) return 0;
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if (!is_utf8_cont(b1) || !is_utf8_cont(b2) || !is_utf8_cont(b3)) return 0;
        if (b0 == 0xF0 && b1 < 0x90) return 0; // Overlong
        if (b0 == 0xF4 && b1 > 0x8F) return 0; // Above U+10FFFF
        out_cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F);
        return 4;
    }
    return 0;
}

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    return -1;
}

} // namespace

GgufDetokenizer::GgufDetokenizer(const GgufVocabView& vocab) {
    load(vocab);
}

GgufDetokenizer::GgufDetokenizer(const UniversalModelLoader& loader) {
    load(loader);
}

bool GgufDetokenizer::load(const GgufVocabView& vocab) {
    if (vocab.tokens.empty()) {
        vocab_ = nullptr;
        tokenizer_model_.clear();
        return false;
    }
    vocab_ = &vocab;
    tokenizer_model_ = vocab.tokenizer_model;
    return true;
}

bool GgufDetokenizer::load(const UniversalModelLoader& loader) {
    return load(loader.get_vocab_view());
}

std::string_view GgufDetokenizer::raw_piece(int32_t token_id) const {
    if (!vocab_ || token_id < 0 || static_cast<size_t>(token_id) >= vocab_->tokens.size()) {
        return {};
    }
    return vocab_->tokens[static_cast<size_t>(token_id)];
}

int32_t GgufDetokenizer::token_type(int32_t token_id) const {
    if (!vocab_ || token_id < 0 || static_cast<size_t>(token_id) >= vocab_->tokens.size()) {
        return static_cast<int32_t>(TokenType::UNKNOWN);
    }
    const size_t idx = static_cast<size_t>(token_id);
    if (!vocab_->token_types_raw || idx >= vocab_->token_types_count) {
        return static_cast<int32_t>(TokenType::NORMAL);
    }
    int32_t val = 1;
    std::memcpy(&val, vocab_->token_types_raw + idx * vocab_->token_type_elem_size, sizeof(int32_t));
    return val;
}

std::string GgufDetokenizer::format_hex_byte(uint8_t b) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out = "<0x00>";
    out[3] = kHex[(b >> 4) & 0x0F];
    out[4] = kHex[b & 0x0F];
    return out;
}

bool GgufDetokenizer::try_parse_hex_byte_token(std::string_view piece, uint8_t& out_byte) {
    if (piece.size() != 6 || piece[0] != '<' || piece[1] != '0' ||
        (piece[2] != 'x' && piece[2] != 'X') || piece[5] != '>') {
        return false;
    }
    const int hi = hex_nibble(piece[3]);
    const int lo = hex_nibble(piece[4]);
    if (hi < 0 || lo < 0) return false;
    out_byte = static_cast<uint8_t>((hi << 4) | lo);
    return true;
}

std::string GgufDetokenizer::decode_gpt2_piece_to_raw_bytes(std::string_view utf8_piece) {
    const auto& lut = gpt2_unicode_to_byte_lut();
    std::string raw;
    raw.reserve(utf8_piece.size());

    size_t i = 0;
    while (i < utf8_piece.size()) {
        uint32_t cp = 0;
        const size_t len = valid_utf8_seq_len(utf8_piece, i, cp);
        if (len > 0) {
            if (cp < lut.size() && lut[cp] >= 0) {
                raw.push_back(static_cast<char>(static_cast<uint8_t>(lut[cp])));
            } else {
                raw.append(utf8_piece.substr(i, len));
            }
            i += len;
        } else {
            raw.push_back(utf8_piece[i]);
            i += 1;
        }
    }
    return raw;
}

std::string GgufDetokenizer::replace_sentencepiece_space(std::string_view utf8_piece) {
    static constexpr std::string_view kSpSpace = "\xE2\x96\x81"; // U+2581 LOWER ONE EIGHTH BLOCK
    std::string out;
    out.reserve(utf8_piece.size());

    size_t i = 0;
    while (i < utf8_piece.size()) {
        if (utf8_piece.substr(i).rfind(kSpSpace, 0) == 0) {
            out.push_back(' ');
            i += kSpSpace.size();
        } else {
            out.push_back(utf8_piece[i]);
            i += 1;
        }
    }
    return out;
}

std::string GgufDetokenizer::render_utf8_with_byte_fallback(std::string_view raw_bytes) {
    std::string out;
    out.reserve(raw_bytes.size());

    size_t i = 0;
    while (i < raw_bytes.size()) {
        uint32_t cp = 0;
        const size_t len = valid_utf8_seq_len(raw_bytes, i, cp);
        if (len == 1) {
            const uint8_t b = static_cast<uint8_t>(raw_bytes[i]);
            if ((b >= 0x20 && b <= 0x7E) || b == '\n' || b == '\r' || b == '\t') {
                out.push_back(static_cast<char>(b));
            } else {
                out.append(format_hex_byte(b));
            }
            i += 1;
        } else if (len >= 2) {
            out.append(raw_bytes.substr(i, len));
            i += len;
        } else {
            out.append(format_hex_byte(static_cast<uint8_t>(raw_bytes[i])));
            i += 1;
        }
    }
    return out;
}

std::string GgufDetokenizer::decode_token(int32_t token_id) const {
    if (!vocab_ || token_id < 0 || static_cast<size_t>(token_id) >= vocab_->tokens.size()) {
        return "<oob:" + std::to_string(token_id) + ">";
    }

    const std::string_view piece = vocab_->tokens[static_cast<size_t>(token_id)];
    const int32_t ttype = token_type(token_id);

    uint8_t parsed_byte = 0;
    if (ttype == static_cast<int32_t>(TokenType::BYTE)) {
        if (try_parse_hex_byte_token(piece, parsed_byte)) {
            return format_hex_byte(parsed_byte);
        }
        if (piece.size() == 1) {
            return format_hex_byte(static_cast<uint8_t>(piece[0]));
        }
        return std::string(piece);
    }

    if (ttype == static_cast<int32_t>(TokenType::CONTROL) ||
        ttype == static_cast<int32_t>(TokenType::USER_DEFINED) ||
        ttype == static_cast<int32_t>(TokenType::UNUSED) ||
        ttype == static_cast<int32_t>(TokenType::UNKNOWN)) {
        return std::string(piece);
    }

    if (tokenizer_model_ == "gpt2") {
        std::string raw = decode_gpt2_piece_to_raw_bytes(piece);
        return render_utf8_with_byte_fallback(raw);
    }

    if (try_parse_hex_byte_token(piece, parsed_byte)) {
        return format_hex_byte(parsed_byte);
    }

    if (tokenizer_model_ == "llama" || tokenizer_model_ == "spm") {
        std::string replaced = replace_sentencepiece_space(piece);
        return render_utf8_with_byte_fallback(replaced);
    }

    return std::string(piece);
}

std::string GgufDetokenizer::decode(const std::vector<int32_t>& token_ids) const {
    std::string result;
    for (int32_t id : token_ids) {
        result.append(decode_token(id));
    }
    return result;
}

} // namespace nexus
