#include "model_loader.hpp"
#include "quantization.hpp"
#include <iostream>
#include <sstream>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <set>

#if defined(NEXUS_PLATFORM_WINDOWS)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <fcntl.h>
    #include <unistd.h>
#endif

namespace nexus {

std::string ModelMetadata::normalize_architecture_family(const std::string& raw) {
    std::string s;
    s.reserve(raw.size());
    for (unsigned char c : raw) s.push_back(static_cast<char>(std::tolower(c)));
    if (s.find("kimi") != std::string::npos || s.find("moonshot") != std::string::npos) return "kimi";
    if (s.find("glm") != std::string::npos || s.find("chatglm") != std::string::npos) return "glm";
    if (s.find("minimax") != std::string::npos) return "minimax";
    if (s.find("deepseek") != std::string::npos) return "deepseek";
    if (s.find("qwen") != std::string::npos) return "qwen";
    if (s.find("mixtral") != std::string::npos || s.find("mistral") != std::string::npos) return "mistral";
    if (s.find("gemma") != std::string::npos) return "gemma";
    if (s.find("phi") != std::string::npos) return "phi";
    if (s.find("llama") != std::string::npos) return "llama";
    return s.empty() ? "llama" : s;
}

UniversalModelLoader::UniversalModelLoader(std::shared_ptr<MemoryTierManager> tier_mgr)
    : tier_mgr_(tier_mgr) {}

UniversalModelLoader::~UniversalModelLoader() {
    unmap_file();
}

void UniversalModelLoader::unmap_file() {
    vocab_view_.clear();
#if defined(NEXUS_PLATFORM_WINDOWS)
    if (mmap_base_) {
        UnmapViewOfFile(mmap_base_);
        mmap_base_ = nullptr;
    }
    if (win_map_handle_) {
        CloseHandle(static_cast<HANDLE>(win_map_handle_));
        win_map_handle_ = nullptr;
    }
    if (win_file_handle_ && win_file_handle_ != INVALID_HANDLE_VALUE) {
        CloseHandle(static_cast<HANDLE>(win_file_handle_));
        win_file_handle_ = nullptr;
    }
#else
    if (mmap_base_ && mmap_base_ != MAP_FAILED) {
        munmap(mmap_base_, mmap_size_);
        mmap_base_ = nullptr;
    }
    if (posix_fd_ >= 0) {
        close(posix_fd_);
        posix_fd_ = -1;
    }
#endif
    mmap_size_ = 0;
}

void UniversalModelLoader::register_aliases(const std::string& name, DataType dt, const TensorShape& shape, const void* ptr) {
    if (!ptr || !tier_mgr_) return;

    auto add_alias = [&](const std::string& alias) {
        if (alias != name && tier_mgr_->get_tensor_view(alias) == nullptr) {
            tier_mgr_->register_parameter_mapped(alias, dt, shape, ptr);
        }
    };

    // 1. Embeddings (Canonical: token_embd)
    if (name == "token_embd" || name == "token_embd.weight" || 
        name == "model.embed_tokens.weight" || name == "tok_embeddings.weight" || 
        name == "embeddings.weight" || name == "embed_tokens.weight") {
        add_alias("token_embd");
        add_alias("token_embd.weight");
        add_alias("model.embed_tokens.weight");
        add_alias("tok_embeddings.weight");
        add_alias("embeddings.weight");
    }

    // 2. LM Head / Output (Canonical: lm_head)
    if (name == "lm_head" || name == "lm_head.weight" || 
        name == "output.weight" || name == "output" || 
        name == "model.lm_head.weight") {
        add_alias("lm_head");
        add_alias("lm_head.weight");
        add_alias("output.weight");
        add_alias("output");
        add_alias("model.lm_head.weight");
    }

    // 3. Final Output Norm (Canonical: output_norm)
    if (name == "output_norm" || name == "output_norm.weight" || 
        name == "model.norm.weight" || name == "norm.weight") {
        add_alias("output_norm");
        add_alias("output_norm.weight");
        add_alias("model.norm.weight");
        add_alias("norm.weight");
    }

    // 4. MTP / Medusa / FastMTP heads (e.g. "mtp_head.0.weight", "mtp.0.weight", "mtp_head.weight",
    // "mtp.eh_proj.weight", "mtp.enorm.weight", "mtp.hnorm.weight", "mtp.shared_head.head.weight")
    if (name.rfind("mtp_head.", 0) == 0 || name.rfind("mtp.", 0) == 0 ||
        name.find(".mtp") != std::string::npos || name.rfind("mtp", 0) == 0) {
        if (name.find("enorm") != std::string::npos) {
            add_alias("mtp.enorm.weight");
        } else if (name.find("hnorm") != std::string::npos) {
            add_alias("mtp.hnorm.weight");
        } else if (name.find("eh_proj") != std::string::npos) {
            add_alias("mtp.eh_proj.weight");
        } else if (name.find("shared_head.head") != std::string::npos) {
            add_alias("mtp.shared_head.head.weight");
            add_alias("mtp.weight");
            add_alias("mtp_head.weight");
        } else {
            std::string idx_str = "0";
            bool has_idx = false;
            for (size_t i = 0; i < name.size(); ++i) {
                if (std::isdigit(static_cast<unsigned char>(name[i]))) {
                    size_t j = i;
                    while (j < name.size() && std::isdigit(static_cast<unsigned char>(name[j]))) {
                        ++j;
                    }
                    idx_str = name.substr(i, j - i);
                    has_idx = true;
                    break;
                }
            }
            add_alias("mtp." + idx_str + ".weight");
            add_alias("mtp_head." + idx_str + ".weight");
            add_alias("mtp." + idx_str);
            add_alias("mtp_head." + idx_str);
            if (!has_idx) {
                add_alias("mtp.weight");
                add_alias("mtp_head.weight");
            }
        }
    }

    // 5. Layer tensors
    std::string l_str;
    std::string suffix;
    bool found_layer = false;

    if (name.rfind("blk.", 0) == 0) {
        size_t next_dot = name.find('.', 4);
        if (next_dot != std::string::npos) {
            l_str = name.substr(4, next_dot - 4);
            suffix = name.substr(next_dot + 1);
            found_layer = true;
        }
    } else if (name.rfind("model.layers.", 0) == 0) {
        size_t next_dot = name.find('.', 13);
        if (next_dot != std::string::npos) {
            l_str = name.substr(13, next_dot - 13);
            suffix = name.substr(next_dot + 1);
            found_layer = true;
        }
    } else if (name.rfind("layers.", 0) == 0) {
        size_t next_dot = name.find('.', 7);
        if (next_dot != std::string::npos) {
            l_str = name.substr(7, next_dot - 7);
            suffix = name.substr(next_dot + 1);
            found_layer = true;
        }
    } else if (name.rfind("transformer.h.", 0) == 0) {
        size_t next_dot = name.find('.', 14);
        if (next_dot != std::string::npos) {
            l_str = name.substr(14, next_dot - 14);
            suffix = name.substr(next_dot + 1);
            found_layer = true;
        }
    }

    if (found_layer) {
        std::string canon_pfx = "layers." + l_str + ".";
        std::string blk_pfx = "blk." + l_str + ".";
        std::string hf_pfx = "model.layers." + l_str + ".";

        // Attention Norm (Canonical: layers.{l}.attn_norm)
        if (suffix == "attn_norm" || suffix == "attn_norm.weight" || 
            suffix == "input_layernorm.weight" || suffix == "input_layernorm" || 
            suffix == "attention_norm.weight" || suffix == "attention_norm" || 
            suffix == "ln_1.weight" || suffix == "ln_1") {
            add_alias(canon_pfx + "attn_norm");
            add_alias(canon_pfx + "attn_norm.weight");
            add_alias(blk_pfx + "attn_norm.weight");
            add_alias(blk_pfx + "attn_norm");
            add_alias(hf_pfx + "input_layernorm.weight");
        }
        // FFN Norm (Canonical: layers.{l}.ffn_norm)
        else if (suffix == "ffn_norm" || suffix == "ffn_norm.weight" || 
                 suffix == "post_attention_layernorm.weight" || suffix == "post_attention_layernorm" || 
                 suffix == "ln_2.weight" || suffix == "ln_2") {
            add_alias(canon_pfx + "ffn_norm");
            add_alias(canon_pfx + "ffn_norm.weight");
            add_alias(blk_pfx + "ffn_norm.weight");
            add_alias(blk_pfx + "ffn_norm");
            add_alias(hf_pfx + "post_attention_layernorm.weight");
        }
        // Q projection (Canonical: layers.{l}.wq)
        else if (suffix == "wq" || suffix == "wq.weight" || 
                 suffix == "attn_q.weight" || suffix == "attn_q" || 
                 suffix == "self_attn.q_proj.weight" || suffix == "self_attn.q_proj" || 
                 suffix == "q_proj.weight" || suffix == "q_proj" || 
                 suffix == "attention.wq.weight") {
            add_alias(canon_pfx + "wq");
            add_alias(canon_pfx + "wq.weight");
            add_alias(blk_pfx + "attn_q.weight");
            add_alias(blk_pfx + "attn_q");
            add_alias(hf_pfx + "self_attn.q_proj.weight");
        }
        // K projection (Canonical: layers.{l}.wk)
        else if (suffix == "wk" || suffix == "wk.weight" || 
                 suffix == "attn_k.weight" || suffix == "attn_k" || 
                 suffix == "self_attn.k_proj.weight" || suffix == "self_attn.k_proj" || 
                 suffix == "k_proj.weight" || suffix == "k_proj" || 
                 suffix == "attention.wk.weight") {
            add_alias(canon_pfx + "wk");
            add_alias(canon_pfx + "wk.weight");
            add_alias(blk_pfx + "attn_k.weight");
            add_alias(blk_pfx + "attn_k");
            add_alias(hf_pfx + "self_attn.k_proj.weight");
        }
        // V projection (Canonical: layers.{l}.wv)
        else if (suffix == "wv" || suffix == "wv.weight" || 
                 suffix == "attn_v.weight" || suffix == "attn_v" || 
                 suffix == "self_attn.v_proj.weight" || suffix == "self_attn.v_proj" || 
                 suffix == "v_proj.weight" || suffix == "v_proj" || 
                 suffix == "attention.wv.weight") {
            add_alias(canon_pfx + "wv");
            add_alias(canon_pfx + "wv.weight");
            add_alias(blk_pfx + "attn_v.weight");
            add_alias(blk_pfx + "attn_v");
            add_alias(hf_pfx + "self_attn.v_proj.weight");
        }
        // Output projection (Canonical: layers.{l}.wo)
        else if (suffix == "wo" || suffix == "wo.weight" || 
                 suffix == "attn_output.weight" || suffix == "attn_output" || 
                 suffix == "attn_out.weight" || suffix == "attn_out" || 
                 suffix == "self_attn.o_proj.weight" || suffix == "self_attn.o_proj" || 
                 suffix == "o_proj.weight" || suffix == "o_proj" || 
                 suffix == "attention.wo.weight") {
            add_alias(canon_pfx + "wo");
            add_alias(canon_pfx + "wo.weight");
            add_alias(blk_pfx + "attn_output.weight");
            add_alias(blk_pfx + "attn_out.weight");
            add_alias(blk_pfx + "attn_output");
            add_alias(hf_pfx + "self_attn.o_proj.weight");
        }
        // FFN Gate (Canonical: layers.{l}.ffn_gate)
        else if (suffix == "ffn_gate" || suffix == "ffn_gate.weight" || 
                 suffix == "mlp.gate_proj.weight" || suffix == "mlp.gate_proj" || 
                 suffix == "gate_proj.weight" || suffix == "gate_proj" || 
                 suffix == "feed_forward.w1.weight" || 
                 suffix == "ffn_gate_exps.weight" || suffix == "ffn_gate_exps") {
            add_alias(canon_pfx + "ffn_gate");
            add_alias(canon_pfx + "ffn_gate.weight");
            add_alias(blk_pfx + "ffn_gate.weight");
            add_alias(blk_pfx + "ffn_gate_exps.weight");
            add_alias(blk_pfx + "ffn_gate");
            add_alias(hf_pfx + "mlp.gate_proj.weight");
        }
        // FFN Up (Canonical: layers.{l}.ffn_up)
        else if (suffix == "ffn_up" || suffix == "ffn_up.weight" || 
                 suffix == "mlp.up_proj.weight" || suffix == "mlp.up_proj" || 
                 suffix == "up_proj.weight" || suffix == "up_proj" || 
                 suffix == "feed_forward.w3.weight" || 
                 suffix == "ffn_up_exps.weight" || suffix == "ffn_up_exps") {
            add_alias(canon_pfx + "ffn_up");
            add_alias(canon_pfx + "ffn_up.weight");
            add_alias(blk_pfx + "ffn_up.weight");
            add_alias(blk_pfx + "ffn_up_exps.weight");
            add_alias(blk_pfx + "ffn_up");
            add_alias(hf_pfx + "mlp.up_proj.weight");
        }
        // FFN Down (Canonical: layers.{l}.ffn_down)
        else if (suffix == "ffn_down" || suffix == "ffn_down.weight" || 
                 suffix == "mlp.down_proj.weight" || suffix == "mlp.down_proj" || 
                 suffix == "down_proj.weight" || suffix == "down_proj" || 
                 suffix == "feed_forward.w2.weight" || 
                 suffix == "ffn_down_exps.weight" || suffix == "ffn_down_exps") {
            add_alias(canon_pfx + "ffn_down");
            add_alias(canon_pfx + "ffn_down.weight");
            add_alias(blk_pfx + "ffn_down.weight");
            add_alias(blk_pfx + "ffn_down_exps.weight");
            add_alias(blk_pfx + "ffn_down");
            add_alias(hf_pfx + "mlp.down_proj.weight");
        }
        // Biases (Qwen & GLM use QKV biases)
        else if (suffix == "attn_q.bias" || suffix == "wq.bias" || suffix == "self_attn.q_proj.bias") {
            add_alias(canon_pfx + "wq.bias");
            add_alias(blk_pfx + "attn_q.bias");
            add_alias(hf_pfx + "self_attn.q_proj.bias");
        }
        else if (suffix == "attn_k.bias" || suffix == "wk.bias" || suffix == "self_attn.k_proj.bias") {
            add_alias(canon_pfx + "wk.bias");
            add_alias(blk_pfx + "attn_k.bias");
            add_alias(hf_pfx + "self_attn.k_proj.bias");
        }
        else if (suffix == "attn_v.bias" || suffix == "wv.bias" || suffix == "self_attn.v_proj.bias") {
            add_alias(canon_pfx + "wv.bias");
            add_alias(blk_pfx + "attn_v.bias");
            add_alias(hf_pfx + "self_attn.v_proj.bias");
        }
        // GLM fused QKV / Gate-Up & ChatGLM encoder layers
        else if (suffix == "self_attention.query_key_value.weight" || suffix == "self_attn.qkv_proj.weight") {
            add_alias(canon_pfx + "qkv_proj.weight");
            add_alias(hf_pfx + "self_attn.qkv_proj.weight");
        }
        else if (suffix == "mlp.dense_h_to_4h.weight" || suffix == "mlp.gate_up_proj.weight") {
            add_alias(canon_pfx + "gate_up_proj.weight");
            add_alias(hf_pfx + "mlp.gate_up_proj.weight");
        }
        else if (suffix == "mlp.dense_4h_to_h.weight") {
            add_alias(canon_pfx + "ffn_down");
            add_alias(canon_pfx + "ffn_down.weight");
            add_alias(blk_pfx + "ffn_down.weight");
            add_alias(hf_pfx + "mlp.down_proj.weight");
        }
        // Kimi K2/K3, Moonshot & DeepSeek-V3 MLA projections
        else if (suffix == "self_attn.kv_a_proj_with_mqa.weight" || suffix == "attn_kv_a_mqa.weight") {
            add_alias(canon_pfx + "kv_a_proj_with_mqa.weight");
            add_alias(blk_pfx + "attn_kv_a_mqa.weight");
        }
        else if (suffix == "self_attn.kv_b_proj.weight" || suffix == "attn_kv_b.weight") {
            add_alias(canon_pfx + "kv_b_proj.weight");
            add_alias(blk_pfx + "attn_kv_b.weight");
        }
        else if (suffix == "self_attn.q_a_proj.weight" || suffix == "attn_q_a.weight") {
            add_alias(canon_pfx + "q_a_proj.weight");
            add_alias(blk_pfx + "attn_q_a.weight");
        }
        else if (suffix == "self_attn.q_b_proj.weight" || suffix == "attn_q_b.weight") {
            add_alias(canon_pfx + "q_b_proj.weight");
            add_alias(blk_pfx + "attn_q_b.weight");
        }
        else if (suffix == "self_attn.kv_a_layernorm.weight" || suffix == "attn_kv_a_norm.weight") {
            add_alias(canon_pfx + "kv_a_layernorm.weight");
            add_alias(blk_pfx + "attn_kv_a_norm.weight");
        }
        else if (suffix == "self_attn.q_a_layernorm.weight" || suffix == "attn_q_a_norm.weight") {
            add_alias(canon_pfx + "q_a_layernorm.weight");
            add_alias(blk_pfx + "attn_q_a_norm.weight");
        }
        // MoE Router Gate (Qwen, Kimi, DeepSeek, GLM-4-MoE, MiniMax)
        else if (suffix == "mlp.gate.weight" || suffix == "block_sparse_moe.gate.weight" || suffix == "ffn_gate_inp.weight") {
            add_alias(canon_pfx + "moe_gate.weight");
            add_alias(blk_pfx + "ffn_gate_inp.weight");
            add_alias(hf_pfx + "mlp.gate.weight");
        }
        // Layer MTP tensors (e.g. blk.{l}.mtp_head.weight, blk.{l}.mtp_head.0.weight)
        else if (suffix.find("mtp") != std::string::npos) {
            add_alias(canon_pfx + suffix);
            add_alias(blk_pfx + suffix);
            add_alias("mtp." + l_str + ".weight");
            add_alias("mtp_head." + l_str + ".weight");
            add_alias("mtp." + l_str);
            add_alias("mtp_head." + l_str);
        }
    }
}

namespace {

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

size_t skip_ws(const std::string& s, size_t pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    return pos;
}

bool parse_json_string_at(const std::string& s, size_t& pos, std::string& out) {
    pos = skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char ch = s[pos++];
        if (ch == '\\' && pos < s.size()) {
            char esc = s[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(esc); break;
            }
        } else if (ch == '"') {
            return true;
        } else {
            out.push_back(ch);
        }
    }
    return false;
}

size_t find_matching_delim(const std::string& s, size_t open_pos, char open_ch, char close_ch) {
    if (open_pos >= s.size() || s[open_pos] != open_ch) return std::string::npos;
    int depth = 0;
    bool in_str = false;
    for (size_t i = open_pos; i < s.size(); ++i) {
        char ch = s[i];
        if (in_str) {
            if (ch == '\\' && i + 1 < s.size()) {
                ++i;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        if (ch == '"') {
            in_str = true;
        } else if (ch == open_ch) {
            ++depth;
        } else if (ch == close_ch) {
            --depth;
            if (depth == 0) return i;
        }
    }
    return std::string::npos;
}

bool extract_json_value_raw(const std::string& obj, const std::string& key, std::string& out_raw) {
    std::string pattern = "\"" + key + "\"";
    size_t pos = 0;
    while ((pos = obj.find(pattern, pos)) != std::string::npos) {
        size_t after = skip_ws(obj, pos + pattern.size());
        if (after < obj.size() && obj[after] == ':') {
            size_t v_start = skip_ws(obj, after + 1);
            if (v_start >= obj.size()) return false;
            char first = obj[v_start];
            if (first == '"') {
                size_t p = v_start;
                std::string tmp;
                if (parse_json_string_at(obj, p, tmp)) {
                    out_raw = "\"" + tmp + "\"";
                    return true;
                }
                return false;
            } else if (first == '{') {
                size_t v_end = find_matching_delim(obj, v_start, '{', '}');
                if (v_end == std::string::npos) return false;
                out_raw = obj.substr(v_start, v_end - v_start + 1);
                return true;
            } else if (first == '[') {
                size_t v_end = find_matching_delim(obj, v_start, '[', ']');
                if (v_end == std::string::npos) return false;
                out_raw = obj.substr(v_start, v_end - v_start + 1);
                return true;
            } else {
                size_t v_end = v_start;
                while (v_end < obj.size() && obj[v_end] != ',' && obj[v_end] != '}' && obj[v_end] != ']' &&
                       !std::isspace(static_cast<unsigned char>(obj[v_end]))) {
                    ++v_end;
                }
                out_raw = obj.substr(v_start, v_end - v_start);
                return !out_raw.empty();
            }
        }
        pos += pattern.size();
    }
    return false;
}

std::vector<uint64_t> parse_uint_array(const std::string& arr_str) {
    std::vector<uint64_t> vals;
    size_t i = 0;
    while (i < arr_str.size()) {
        if (std::isdigit(static_cast<unsigned char>(arr_str[i]))) {
            size_t j = i;
            while (j < arr_str.size() && std::isdigit(static_cast<unsigned char>(arr_str[j]))) ++j;
            vals.push_back(std::stoull(arr_str.substr(i, j - i)));
            i = j;
        } else {
            ++i;
        }
    }
    return vals;
}

std::vector<std::string> parse_safetensors_index_shards(const std::string& index_json) {
    std::vector<std::string> ordered;
    std::set<std::string> seen;
    std::string wm_raw;
    if (!extract_json_value_raw(index_json, "weight_map", wm_raw) || wm_raw.front() != '{') {
        return ordered;
    }
    size_t p = 1;
    while (p < wm_raw.size()) {
        p = skip_ws(wm_raw, p);
        if (p >= wm_raw.size() || wm_raw[p] == '}') break;
        if (wm_raw[p] == ',') { ++p; continue; }
        std::string key, val;
        if (!parse_json_string_at(wm_raw, p, key)) break;
        p = skip_ws(wm_raw, p);
        if (p >= wm_raw.size() || wm_raw[p] != ':') break;
        ++p;
        if (!parse_json_string_at(wm_raw, p, val)) break;
        if (!val.empty() && seen.insert(val).second) {
            ordered.push_back(val);
        }
    }
    return ordered;
}

void update_max_layer_from_name(const std::string& t_name, size_t& max_layer, bool& found_layer) {
    auto check_prefix = [&](const std::string& pfx) {
        size_t pos = t_name.find(pfx);
        if (pos == std::string::npos) return;
        size_t d0 = pos + pfx.size();
        size_t dot = t_name.find('.', d0);
        if (dot != std::string::npos && dot > d0) {
            try {
                size_t l_idx = std::stoul(t_name.substr(d0, dot - d0));
                if (!found_layer || l_idx > max_layer) {
                    max_layer = l_idx;
                    found_layer = true;
                }
            } catch (...) {}
        }
    };
    check_prefix("model.layers.");
    if (t_name.find("model.layers.") == std::string::npos) {
        check_prefix("layers.");
    }
    check_prefix("blk.");
    check_prefix("transformer.h.");
}

} // namespace

bool UniversalModelLoader::load_hf_config_json(const std::string& config_path) {
    std::ifstream f(config_path);
    if (!f.is_open()) return false;
    std::string cfg((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (cfg.empty()) return false;

    std::string raw;
    if (extract_json_value_raw(cfg, "model_type", raw) && raw.size() >= 2 && raw.front() == '"') {
        metadata_.architecture = raw.substr(1, raw.size() - 2);
    } else if (extract_json_value_raw(cfg, "architectures", raw) && raw.front() == '[') {
        size_t q0 = raw.find('"');
        if (q0 != std::string::npos) {
            size_t q1 = raw.find('"', q0 + 1);
            if (q1 != std::string::npos) metadata_.architecture = raw.substr(q0 + 1, q1 - q0 - 1);
        }
    }

    auto read_u32 = [&](const char* k, uint32_t& dst) -> bool {
        if (extract_json_value_raw(cfg, k, raw) && raw != "null") {
            try {
                dst = static_cast<uint32_t>(std::stoul(trim_ws(raw)));
                return true;
            } catch (...) {}
        }
        return false;
    };
    auto read_f32 = [&](const char* k, float& dst) -> bool {
        if (extract_json_value_raw(cfg, k, raw) && raw != "null") {
            try {
                dst = std::stof(trim_ws(raw));
                return true;
            } catch (...) {}
        }
        return false;
    };

    read_u32("vocab_size", metadata_.vocab_size);
    read_u32("hidden_size", metadata_.hidden_size);
    read_u32("intermediate_size", metadata_.intermediate_size);
    read_u32("num_hidden_layers", metadata_.num_hidden_layers);
    read_u32("num_attention_heads", metadata_.num_attention_heads);
    if (!read_u32("num_key_value_heads", metadata_.num_key_value_heads)) {
        metadata_.num_key_value_heads = metadata_.num_attention_heads;
    }
    read_u32("head_dim", metadata_.head_dim);
    read_u32("max_position_embeddings", metadata_.max_position_embeddings);
    read_f32("rms_norm_eps", metadata_.rms_norm_eps);
    read_f32("rope_theta", metadata_.rope_theta);
    if (read_u32("num_local_experts", metadata_.num_experts) ||
        read_u32("num_experts", metadata_.num_experts) ||
        read_u32("n_routed_experts", metadata_.num_experts)) {
        metadata_.is_moe = (metadata_.num_experts > 1);
    }
    read_u32("num_experts_per_tok", metadata_.num_experts_per_tok);
    read_u32("n_shared_experts", metadata_.num_shared_experts);

    // MLA parameters (Kimi K2/K3, Moonshot, DeepSeek-V2/V3)
    if (read_u32("kv_lora_rank", metadata_.kv_lora_rank) && metadata_.kv_lora_rank > 0) {
        metadata_.is_mla = true;
    }
    read_u32("q_lora_rank", metadata_.q_lora_rank);
    read_u32("qk_nope_head_dim", metadata_.qk_nope_head_dim);
    read_u32("qk_rope_head_dim", metadata_.qk_rope_head_dim);
    read_u32("v_head_dim", metadata_.v_head_dim);

    // GLM partial RoPE & QKV bias
    read_f32("partial_rotary_factor", metadata_.partial_rotary_factor);
    if (extract_json_value_raw(cfg, "add_qkv_bias", raw) || extract_json_value_raw(cfg, "qkv_bias", raw)) {
        metadata_.has_qkv_bias = (raw.find("true") != std::string::npos);
    }

    metadata_.architecture_family = ModelMetadata::normalize_architecture_family(metadata_.architecture);
    if (metadata_.architecture_family == "minimax") {
        metadata_.is_hybrid_linear_attn = true;
    }

    config_loaded_ = true;
    return true;
}

NexusStatus UniversalModelLoader::load_model(const std::string& model_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(model_path);

    config_loaded_ = false;
    metadata_ = ModelMetadata{};

    if (fs::is_directory(p, ec)) {
        fs::path cfg_p = p / "config.json";
        if (fs::exists(cfg_p, ec)) {
            load_hf_config_json(cfg_p.string());
        }

        fs::path idx_p = p / "model.safetensors.index.json";
        if (fs::exists(idx_p, ec)) {
            std::ifstream idxf(idx_p.string());
            std::string idx_json((std::istreambuf_iterator<char>(idxf)), std::istreambuf_iterator<char>());
            auto shards = parse_safetensors_index_shards(idx_json);
            if (!shards.empty()) {
                detected_format_ = ModelFormat::SAFETENSORS;
                for (size_t i = 0; i < shards.size(); ++i) {
                    NexusStatus st = load_safetensors_shard((p / shards[i]).string(), i == 0);
                    if (st != NexusStatus::SUCCESS) return st;
                }
                finalize_safetensors_load();
                return NexusStatus::SUCCESS;
            }
        }

        fs::path single_st = p / "model.safetensors";
        if (fs::exists(single_st, ec)) {
            detected_format_ = ModelFormat::SAFETENSORS;
            NexusStatus st = load_safetensors_shard(single_st.string(), true);
            if (st == NexusStatus::SUCCESS) finalize_safetensors_load();
            return st;
        }

        std::vector<fs::path> st_files;
        std::vector<fs::path> gguf_files;
        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            auto ext = entry.path().extension().string();
            if (ext == ".safetensors") st_files.push_back(entry.path());
            else if (ext == ".gguf") gguf_files.push_back(entry.path());
        }
        std::sort(st_files.begin(), st_files.end());
        std::sort(gguf_files.begin(), gguf_files.end());

        if (!st_files.empty()) {
            detected_format_ = ModelFormat::SAFETENSORS;
            for (size_t i = 0; i < st_files.size(); ++i) {
                NexusStatus st = load_safetensors_shard(st_files[i].string(), i == 0);
                if (st != NexusStatus::SUCCESS) return st;
            }
            finalize_safetensors_load();
            return NexusStatus::SUCCESS;
        }
        if (!gguf_files.empty()) {
            detected_format_ = ModelFormat::GGUF;
            return load_gguf(gguf_files[0].string());
        }

        std::cerr << "[UniversalModelLoader] No supported model files found in directory: " << model_path << std::endl;
        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
    }

    if (model_path.find(".index.json") != std::string::npos) {
        fs::path parent = p.parent_path();
        if (!parent.empty() && fs::exists(parent / "config.json", ec)) {
            load_hf_config_json((parent / "config.json").string());
        }
        std::ifstream idxf(model_path);
        std::string idx_json((std::istreambuf_iterator<char>(idxf)), std::istreambuf_iterator<char>());
        auto shards = parse_safetensors_index_shards(idx_json);
        if (shards.empty()) return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
        detected_format_ = ModelFormat::SAFETENSORS;
        for (size_t i = 0; i < shards.size(); ++i) {
            fs::path sp = parent.empty() ? fs::path(shards[i]) : (parent / shards[i]);
            NexusStatus st = load_safetensors_shard(sp.string(), i == 0);
            if (st != NexusStatus::SUCCESS) return st;
        }
        finalize_safetensors_load();
        return NexusStatus::SUCCESS;
    }

    if (model_path.find(".safetensors") != std::string::npos) {
        fs::path parent = p.parent_path();
        if (!parent.empty() && fs::exists(parent / "config.json", ec)) {
            load_hf_config_json((parent / "config.json").string());
        }
        detected_format_ = ModelFormat::SAFETENSORS;
        NexusStatus st = load_safetensors_shard(model_path, true);
        if (st == NexusStatus::SUCCESS) finalize_safetensors_load();
        return st;
    } else if (model_path.find(".gguf") != std::string::npos) {
        detected_format_ = ModelFormat::GGUF;
        return load_gguf(model_path);
    } else if (model_path.find(".bin") != std::string::npos || model_path.find(".pt") != std::string::npos) {
        detected_format_ = ModelFormat::PYTORCH_BIN;
        return load_pytorch_bin(model_path);
    } else if (model_path.find(".onnx") != std::string::npos) {
        detected_format_ = ModelFormat::ONNX;
        return load_onnx(model_path);
    } else {
        detected_format_ = ModelFormat::RAW_BINARY;
        NexusStatus st = load_safetensors_shard(model_path, true);
        if (st == NexusStatus::SUCCESS) finalize_safetensors_load();
        return st;
    }
}

NexusStatus UniversalModelLoader::load_safetensors(const std::string& filepath) {
    namespace fs = std::filesystem;
    std::error_code ec;
    config_loaded_ = false;
    metadata_ = ModelMetadata{};
    fs::path parent = fs::path(filepath).parent_path();
    if (!parent.empty() && fs::exists(parent / "config.json", ec)) {
        load_hf_config_json((parent / "config.json").string());
    }
    NexusStatus st = load_safetensors_shard(filepath, true);
    if (st == NexusStatus::SUCCESS) finalize_safetensors_load();
    return st;
}

NexusStatus UniversalModelLoader::load_safetensors_shard(const std::string& filepath, bool clear_existing) {
    if (clear_existing) {
        if (tier_mgr_) {
            tier_mgr_->clear_registry();
        }
        loaded_tensors_.clear();
        vocab_view_.clear();
    }

    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[UniversalModelLoader] Cannot open SafeTensors file: " << filepath << std::endl;
        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
    }

    uint64_t header_size = 0;
    file.read(reinterpret_cast<char*>(&header_size), sizeof(header_size));
    if (!file.good() || header_size == 0 || header_size > 100ULL * 1024 * 1024) {
        std::cerr << "[UniversalModelLoader] Invalid SafeTensors header size: " << header_size << std::endl;
        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
    }

    std::string header_json(header_size, '\0');
    file.read(&header_json[0], header_size);
    if (!file.good()) {
        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
    }

    uint64_t data_base_offset = 8 + header_size;

    size_t pos = skip_ws(header_json, 0);
    if (pos >= header_json.size() || header_json[pos] != '{') {
        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
    }
    ++pos;

    while (pos < header_json.size()) {
        pos = skip_ws(header_json, pos);
        if (pos >= header_json.size() || header_json[pos] == '}') break;
        if (header_json[pos] == ',') { ++pos; continue; }

        std::string t_name;
        if (!parse_json_string_at(header_json, pos, t_name)) break;
        pos = skip_ws(header_json, pos);
        if (pos >= header_json.size() || header_json[pos] != ':') break;
        ++pos;
        pos = skip_ws(header_json, pos);
        if (pos >= header_json.size() || header_json[pos] != '{') break;
        size_t obj_end = find_matching_delim(header_json, pos, '{', '}');
        if (obj_end == std::string::npos) break;

        std::string obj_str = header_json.substr(pos, obj_end - pos + 1);
        pos = obj_end + 1;

        if (t_name == "__metadata__") {
            continue;
        }

        std::string dt_raw, shape_raw, offsets_raw;
        if (!extract_json_value_raw(obj_str, "dtype", dt_raw) ||
            !extract_json_value_raw(obj_str, "data_offsets", offsets_raw)) {
            continue;
        }
        std::string dt_str = (dt_raw.size() >= 2 && dt_raw.front() == '"')
            ? dt_raw.substr(1, dt_raw.size() - 2)
            : dt_raw;

        DataType dt = DataType::FP32;
        if (dt_str == "F16") dt = DataType::FP16;
        else if (dt_str == "BF16") dt = DataType::BF16;
        else if (dt_str == "F8_E4M3") dt = DataType::FP8_E4M3;
        else if (dt_str == "I8") dt = DataType::INT8;

        auto offsets = parse_uint_array(offsets_raw);
        if (offsets.size() < 2 || offsets[1] < offsets[0]) continue;
        uint64_t o_start = offsets[0];
        uint64_t o_end = offsets[1];
        size_t t_bytes = static_cast<size_t>(o_end - o_start);

        TensorShape shape;
        if (extract_json_value_raw(obj_str, "shape", shape_raw)) {
            auto dims_u64 = parse_uint_array(shape_raw);
            for (uint64_t d : dims_u64) shape.dims.push_back(static_cast<size_t>(d));
        }
        if (shape.dims.empty()) {
            size_t bits = get_element_size_bits(dt);
            size_t elem_bytes = std::max<size_t>(1, (bits + 7) / 8);
            shape.dims = { t_bytes / elem_bytes };
        }

        file.seekg(static_cast<std::streamoff>(data_base_offset + o_start));
        std::vector<char> buf(t_bytes);
        if (t_bytes > 0) {
            file.read(buf.data(), static_cast<std::streamsize>(t_bytes));
        }

        if (tier_mgr_) {
            tier_mgr_->register_parameter(t_name, dt, shape, buf.data());
            loaded_tensors_.push_back(t_name);
            auto tv = tier_mgr_->get_tensor_view(t_name);
            if (tv && tv->host_ptr) {
                register_aliases(t_name, dt, shape, tv->host_ptr);
            }
        }
    }
    return NexusStatus::SUCCESS;
}

void UniversalModelLoader::finalize_safetensors_load() {
    if (tier_mgr_) {
        auto tv_st_out = tier_mgr_->get_tensor_view("lm_head");
        if (!tv_st_out) tv_st_out = tier_mgr_->get_tensor_view("output.weight");
        auto tv_st_emb = tier_mgr_->get_tensor_view("token_embd");
        if (!tv_st_emb) tv_st_emb = tier_mgr_->get_tensor_view("token_embd.weight");
        if (!tv_st_out && tv_st_emb) {
            tier_mgr_->register_parameter_mapped("output.weight", tv_st_emb->dtype, tv_st_emb->shape, tv_st_emb->host_ptr);
            tier_mgr_->register_parameter_mapped("lm_head", tv_st_emb->dtype, tv_st_emb->shape, tv_st_emb->host_ptr);
        }

        if (!config_loaded_) {
            size_t max_l = 0;
            bool found_l = false;
            for (const auto& name : loaded_tensors_) {
                update_max_layer_from_name(name, max_l, found_l);
            }
            if (found_l) {
                metadata_.num_hidden_layers = static_cast<uint32_t>(max_l + 1);
            }
            if (tv_st_emb && tv_st_emb->shape.dims.size() >= 2) {
                metadata_.vocab_size = static_cast<uint32_t>(tv_st_emb->shape.dims[0]);
                metadata_.hidden_size = static_cast<uint32_t>(tv_st_emb->shape.dims[1]);
            }
            if (auto* tv_gate = tier_mgr_->get_tensor_view("layers.0.ffn_gate")) {
                if (tv_gate->shape.dims.size() >= 2) {
                    metadata_.intermediate_size = static_cast<uint32_t>(tv_gate->shape.dims[0]);
                }
            }
            if (metadata_.hidden_size > 0) {
                uint32_t heads = (metadata_.hidden_size >= 64) ? (metadata_.hidden_size / 64) : 4;
                if (heads == 0) heads = 4;
                while (heads > 1 && (metadata_.hidden_size % heads) != 0) --heads;
                metadata_.num_attention_heads = heads;
                metadata_.num_key_value_heads = heads;
                if (auto* tv_wk = tier_mgr_->get_tensor_view("layers.0.wk")) {
                    if (tv_wk->shape.dims.size() >= 2 && metadata_.num_attention_heads > 0) {
                        uint32_t hd = metadata_.hidden_size / metadata_.num_attention_heads;
                        if (hd > 0 && (tv_wk->shape.dims[0] % hd) == 0) {
                            metadata_.num_key_value_heads = static_cast<uint32_t>(tv_wk->shape.dims[0] / hd);
                        }
                    }
                }
            }
        }
    }

    std::cout << "[UniversalModelLoader] Loaded " << loaded_tensors_.size()
              << " SafeTensors parameters into Tier 1 Host RAM ("
              << metadata_.num_hidden_layers << " layers, hidden="
              << metadata_.hidden_size << ", heads="
              << metadata_.num_attention_heads << ", kv_heads="
              << metadata_.num_key_value_heads << ", vocab="
              << metadata_.vocab_size << ")." << std::endl;
    vocab_view_.is_mapped = !vocab_view_.tokens.empty();
    metadata_.is_loaded = true;
}

NexusStatus UniversalModelLoader::load_gguf(const std::string& filepath) {
    unmap_file();

    if (tier_mgr_) {
        tier_mgr_->clear_registry();
    }
    loaded_tensors_.clear();
    vocab_view_.clear();

#if defined(NEXUS_PLATFORM_WINDOWS)
    HANDLE hFile = CreateFileA(
        filepath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
        NULL
    );
    if (hFile == INVALID_HANDLE_VALUE) {
        std::cerr << "[UniversalModelLoader] Cannot open GGUF file: " << filepath << std::endl;
        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
    }
    win_file_handle_ = static_cast<void*>(hFile);

    LARGE_INTEGER fs;
    if (!GetFileSizeEx(hFile, &fs) || fs.QuadPart == 0) {
        std::cerr << "[UniversalModelLoader] Failed to get file size: " << filepath << std::endl;
        unmap_file();
        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
    }
    mmap_size_ = static_cast<size_t>(fs.QuadPart);

    HANDLE hMap = CreateFileMappingA(
        hFile,
        NULL,
        PAGE_READONLY,
        0,
        0,
        NULL
    );
    if (!hMap) {
        std::cerr << "[UniversalModelLoader] CreateFileMapping failed for: " << filepath << std::endl;
        unmap_file();
        return NexusStatus::ERROR_OUT_OF_HOST_MEMORY;
    }
    win_map_handle_ = static_cast<void*>(hMap);

    void* pView = MapViewOfFile(
        hMap,
        FILE_MAP_READ,
        0,
        0,
        0
    );
    if (!pView) {
        std::cerr << "[UniversalModelLoader] MapViewOfFile failed for: " << filepath << std::endl;
        unmap_file();
        return NexusStatus::ERROR_OUT_OF_HOST_MEMORY;
    }
    mmap_base_ = pView;
#else
    posix_fd_ = open(filepath.c_str(), O_RDONLY);
    if (posix_fd_ < 0) {
        std::cerr << "[UniversalModelLoader] Cannot open GGUF file: " << filepath << std::endl;
        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
    }
    struct stat st;
    if (fstat(posix_fd_, &st) != 0 || st.st_size == 0) {
        std::cerr << "[UniversalModelLoader] Failed to get file size: " << filepath << std::endl;
        unmap_file();
        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
    }
    mmap_size_ = static_cast<size_t>(st.st_size);

    mmap_base_ = mmap(NULL, mmap_size_, PROT_READ, MAP_SHARED, posix_fd_, 0);
    if (mmap_base_ == MAP_FAILED) {
        mmap_base_ = nullptr;
        std::cerr << "[UniversalModelLoader] mmap failed for: " << filepath << std::endl;
        unmap_file();
        return NexusStatus::ERROR_OUT_OF_HOST_MEMORY;
    }
#if defined(MADV_RANDOM)
    madvise(mmap_base_, mmap_size_, MADV_RANDOM);
#endif
#endif

    const uint8_t* ptr = static_cast<const uint8_t*>(mmap_base_);
    const uint8_t* end = ptr + mmap_size_;

    // Check magic: 'GGUF' (0x46554747)
    if (ptr + 16 > end) {
        unmap_file();
        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
    }
    uint32_t magic = *reinterpret_cast<const uint32_t*>(ptr); ptr += 4;
    if (magic != 0x46554747) {
        std::cerr << "[UniversalModelLoader] File does not have GGUF magic bytes." << std::endl;
        unmap_file();
        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
    }

    uint32_t version = *reinterpret_cast<const uint32_t*>(ptr); ptr += 4;
    uint64_t tensor_count = *reinterpret_cast<const uint64_t*>(ptr); ptr += 8;
    uint64_t metadata_kv_count = *reinterpret_cast<const uint64_t*>(ptr); ptr += 8;

    std::cout << "[UniversalModelLoader] Zero-Copy Memory-Mapped GGUF v" << version 
              << " (" << (mmap_size_ / (1024 * 1024)) << " MB, "
              << tensor_count << " tensors, " 
              << metadata_kv_count << " metadata KV pairs)." << std::endl;

    uint32_t alignment = 32;

    auto read_string = [&](std::string& out) -> bool {
        if (ptr + 8 > end) return false;
        uint64_t slen = *reinterpret_cast<const uint64_t*>(ptr); ptr += 8;
        if (ptr + slen > end) return false;
        out.assign(reinterpret_cast<const char*>(ptr), slen);
        ptr += slen;
        return true;
    };

    // Parse metadata KV pairs
    for (uint64_t i = 0; i < metadata_kv_count; ++i) {
        std::string key;
        if (!read_string(key)) {
            unmap_file();
            return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
        }

        if (ptr + 4 > end) {
            unmap_file();
            return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
        }
        uint32_t val_type = *reinterpret_cast<const uint32_t*>(ptr); ptr += 4;

        if (val_type == 8) { // STRING
            std::string str_val;
            if (!read_string(str_val)) {
                unmap_file();
                return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
            }
            if (key == "general.architecture") {
                metadata_.architecture = str_val;
            } else if (key == "tokenizer.ggml.model") {
                vocab_view_.tokenizer_model = str_val;
            } else if (key == "tokenizer.ggml.pre") {
                vocab_view_.tokenizer_pre = str_val;
            }
            metadata_.custom_attributes[key] = str_val;
        } else if (val_type == 9) { // ARRAY
            if (ptr + 12 > end) {
                unmap_file();
                return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
            }
            uint32_t elem_type = *reinterpret_cast<const uint32_t*>(ptr); ptr += 4;
            uint64_t arr_len = *reinterpret_cast<const uint64_t*>(ptr); ptr += 8;

            const bool is_tokens_key = (key == "tokenizer.ggml.tokens");
            if (is_tokens_key || key.find(".tokens") != std::string::npos) {
                if (arr_len > 0) {
                    metadata_.vocab_size = static_cast<uint32_t>(arr_len);
                }
            }

            if (elem_type == 8) { // Array of strings
                if (is_tokens_key) {
                    vocab_view_.tokens.clear();
                    vocab_view_.tokens.reserve(static_cast<size_t>(arr_len));
                }
                for (uint64_t a = 0; a < arr_len; ++a) {
                    if (ptr + 8 > end) {
                        unmap_file();
                        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
                    }
                    uint64_t slen = *reinterpret_cast<const uint64_t*>(ptr); ptr += 8;
                    if (ptr + slen > end) {
                        unmap_file();
                        return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
                    }
                    if (is_tokens_key) {
                        vocab_view_.tokens.emplace_back(
                            reinterpret_cast<const char*>(ptr),
                            static_cast<size_t>(slen)
                        );
                    }
                    ptr += slen;
                }
            } else {
                size_t el_sz = 1;
                if (elem_type == 0 || elem_type == 1 || elem_type == 7) el_sz = 1;
                else if (elem_type == 2 || elem_type == 3) el_sz = 2;
                else if (elem_type == 4 || elem_type == 5 || elem_type == 6) el_sz = 4;
                else if (elem_type == 10 || elem_type == 11 || elem_type == 12) el_sz = 8;

                size_t total_skip = arr_len * el_sz;
                if (ptr + total_skip > end) {
                    unmap_file();
                    return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
                }
                if (key == "tokenizer.ggml.token_type" && (elem_type == 4 || elem_type == 5)) {
                    vocab_view_.token_types_raw = ptr;
                    vocab_view_.token_types_count = static_cast<size_t>(arr_len);
                    vocab_view_.token_type_elem_size = 4;
                }
                ptr += total_skip;
            }
        } else {
            // Scalar values
            uint64_t uint_val = 0;
            float float_val = 0.0f;
            bool is_num = false;

            if (val_type == 0 || val_type == 1 || val_type == 7) {
                if (ptr + 1 > end) { unmap_file(); return NexusStatus::ERROR_FORMAT_UNSUPPORTED; }
                uint_val = *ptr++;
                is_num = true;
            } else if (val_type == 2 || val_type == 3) {
                if (ptr + 2 > end) { unmap_file(); return NexusStatus::ERROR_FORMAT_UNSUPPORTED; }
                uint_val = *reinterpret_cast<const uint16_t*>(ptr); ptr += 2;
                is_num = true;
            } else if (val_type == 4 || val_type == 5) {
                if (ptr + 4 > end) { unmap_file(); return NexusStatus::ERROR_FORMAT_UNSUPPORTED; }
                uint_val = *reinterpret_cast<const uint32_t*>(ptr); ptr += 4;
                is_num = true;
            } else if (val_type == 6) {
                if (ptr + 4 > end) { unmap_file(); return NexusStatus::ERROR_FORMAT_UNSUPPORTED; }
                float_val = *reinterpret_cast<const float*>(ptr); ptr += 4;
                uint_val = static_cast<uint64_t>(float_val);
                is_num = true;
            } else if (val_type == 10 || val_type == 11) {
                if (ptr + 8 > end) { unmap_file(); return NexusStatus::ERROR_FORMAT_UNSUPPORTED; }
                uint_val = *reinterpret_cast<const uint64_t*>(ptr); ptr += 8;
                is_num = true;
            } else if (val_type == 12) {
                if (ptr + 8 > end) { unmap_file(); return NexusStatus::ERROR_FORMAT_UNSUPPORTED; }
                double dval = *reinterpret_cast<const double*>(ptr); ptr += 8;
                float_val = static_cast<float>(dval);
                uint_val = static_cast<uint64_t>(dval);
                is_num = true;
            }

            if (is_num) {
                if (val_type == 6 || val_type == 12) {
                    metadata_.custom_attributes[key] = std::to_string(float_val);
                } else {
                    metadata_.custom_attributes[key] = std::to_string(uint_val);
                }
                if (key == "general.alignment") {
                    alignment = static_cast<uint32_t>(uint_val > 0 ? uint_val : 32);
                } else if (key.find(".context_length") != std::string::npos) {
                    metadata_.max_position_embeddings = static_cast<uint32_t>(uint_val);
                } else if (key.find(".embedding_length") != std::string::npos) {
                    metadata_.hidden_size = static_cast<uint32_t>(uint_val);
                } else if (key.find(".feed_forward_length") != std::string::npos) {
                    metadata_.intermediate_size = static_cast<uint32_t>(uint_val);
                } else if (key.find(".block_count") != std::string::npos) {
                    metadata_.num_hidden_layers = static_cast<uint32_t>(uint_val);
                } else if (key.find(".attention.head_count_kv") != std::string::npos) {
                    metadata_.num_key_value_heads = static_cast<uint32_t>(uint_val);
                } else if (key.find(".attention.head_count") != std::string::npos) {
                    metadata_.num_attention_heads = static_cast<uint32_t>(uint_val);
                } else if (key.find(".attention.key_length") != std::string::npos) {
                    metadata_.head_dim = static_cast<uint32_t>(uint_val);
                } else if (key.find(".rope.freq_base") != std::string::npos) {
                    metadata_.rope_theta = (float_val > 0.0f) ? float_val : static_cast<float>(uint_val);
                } else if (key.find(".layer_norm_rms_epsilon") != std::string::npos || key.find(".rms_norm_eps") != std::string::npos) {
                    metadata_.rms_norm_eps = (float_val > 0.0f) ? float_val : 1e-5f;
                } else if (key.find(".vocab_size") != std::string::npos) {
                    metadata_.vocab_size = static_cast<uint32_t>(uint_val);
                } else if (key.find(".expert_count") != std::string::npos) {
                    metadata_.num_experts = static_cast<uint32_t>(uint_val);
                    metadata_.is_moe = (metadata_.num_experts > 1);
                } else if (key.find(".expert_used_count") != std::string::npos) {
                    metadata_.num_experts_per_tok = static_cast<uint32_t>(uint_val);
                } else if (key == "tokenizer.ggml.bos_token_id") {
                    vocab_view_.bos_token_id = static_cast<int32_t>(uint_val);
                } else if (key == "tokenizer.ggml.eos_token_id") {
                    vocab_view_.eos_token_id = static_cast<int32_t>(uint_val);
                } else if (key == "tokenizer.ggml.padding_token_id") {
                    vocab_view_.padding_token_id = static_cast<int32_t>(uint_val);
                }
            }
        }
    }

    // Parse tensor info headers
    struct GGUFTensorInfo {
        std::string name;
        std::vector<size_t> dims;
        uint32_t ggml_type = 0;
        uint64_t offset = 0;
    };
    std::vector<GGUFTensorInfo> tensor_infos;
    tensor_infos.reserve(tensor_count);

    for (uint64_t i = 0; i < tensor_count; ++i) {
        std::string t_name;
        if (!read_string(t_name)) {
            unmap_file();
            return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
        }

        if (ptr + 4 > end) {
            unmap_file();
            return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
        }
        uint32_t n_dims = *reinterpret_cast<const uint32_t*>(ptr); ptr += 4;
        if (n_dims > 8) {
            unmap_file();
            return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
        }

        GGUFTensorInfo info;
        info.name = t_name;

        for (uint32_t d = 0; d < n_dims; ++d) {
            if (ptr + 8 > end) {
                unmap_file();
                return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
            }
            uint64_t dim_val = *reinterpret_cast<const uint64_t*>(ptr); ptr += 8;
            info.dims.push_back(static_cast<size_t>(dim_val));
        }

        if (ptr + 12 > end) {
            unmap_file();
            return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
        }
        info.ggml_type = *reinterpret_cast<const uint32_t*>(ptr); ptr += 4;
        info.offset = *reinterpret_cast<const uint64_t*>(ptr); ptr += 8;

        tensor_infos.push_back(std::move(info));
    }

    // Align to get tensor data base offset
    size_t cur_offset = static_cast<size_t>(ptr - static_cast<const uint8_t*>(mmap_base_));
    size_t tensor_data_base = (cur_offset + alignment - 1) & ~(alignment - 1);

    loaded_tensors_.clear();
    size_t max_layer_idx = 0;
    bool found_any_layer = false;

    // Zero-copy register each mapped tensor into MemoryTierManager
    for (const auto& info : tensor_infos) {
        size_t full_tensor_offset = tensor_data_base + info.offset;
        if (full_tensor_offset >= mmap_size_) {
            std::cerr << "[UniversalModelLoader] Tensor offset out of file bounds: " << info.name << std::endl;
            continue;
        }
        const void* mapped_tensor_ptr = static_cast<const char*>(mmap_base_) + full_tensor_offset;

        DataType dt = DataType::UNKNOWN;
        if (info.ggml_type == 0) dt = DataType::FP32;
        else if (info.ggml_type == 1) dt = DataType::FP16;
        else if (info.ggml_type == 2 || info.ggml_type == 3) dt = DataType::GGUF_Q4_0;
        else if (info.ggml_type == 6 || info.ggml_type == 7) dt = DataType::GGUF_Q5_0;
        else if (info.ggml_type == 8 || info.ggml_type == 9) dt = DataType::GGUF_Q8_0;
        else if (info.ggml_type == 10) dt = DataType::GGUF_Q2_K;
        else if (info.ggml_type == 11) dt = DataType::GGUF_Q3_K;
        else if (info.ggml_type == 12) dt = DataType::GGUF_Q4_K;
        else if (info.ggml_type == 13) dt = DataType::GGUF_Q5_K;
        else if (info.ggml_type == 14) dt = DataType::GGUF_Q6_K;
        else if (info.ggml_type == 24 || info.ggml_type == 25 || info.ggml_type == 30) dt = DataType::BF16;
        else if (info.ggml_type == 39) dt = DataType::MXFP4;
        else {
            std::cerr << "[UniversalModelLoader] FATAL: Unsupported GGML type "
                      << info.ggml_type << " for tensor '" << info.name << "'" << std::endl;
            return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
        }

        TensorShape shape;
        shape.dims = info.dims;

        if (dt == DataType::MXFP4) {
            size_t elements = shape.num_elements();
            if (elements % 32 != 0) {
                std::cerr << "[UniversalModelLoader] FATAL: MXFP4 tensor '" << info.name
                          << "' element count (" << elements << ") is not divisible by block size 32" << std::endl;
                return NexusStatus::ERROR_FORMAT_UNSUPPORTED;
            }
        }

        tier_mgr_->register_parameter_mapped(info.name, dt, shape, mapped_tensor_ptr);
        loaded_tensors_.push_back(info.name);

        // Discover layer index
        size_t blk_pos = info.name.find("blk.");
        if (blk_pos != std::string::npos) {
            size_t next_dot = info.name.find('.', blk_pos + 4);
            if (next_dot != std::string::npos) {
                try {
                    size_t l_idx = std::stoul(info.name.substr(blk_pos + 4, next_dot - (blk_pos + 4)));
                    if (l_idx > max_layer_idx) max_layer_idx = l_idx;
                    found_any_layer = true;
                } catch (...) {}
            }
        }
        size_t layer_pos = info.name.find("model.layers.");
        if (layer_pos != std::string::npos) {
            size_t next_dot = info.name.find('.', layer_pos + 13);
            if (next_dot != std::string::npos) {
                try {
                    size_t l_idx = std::stoul(info.name.substr(layer_pos + 13, next_dot - (layer_pos + 13)));
                    if (l_idx > max_layer_idx) max_layer_idx = l_idx;
                    found_any_layer = true;
                } catch (...) {}
            }
        }
        size_t canon_layer_pos = info.name.find("layers.");
        if (canon_layer_pos != std::string::npos && info.name.find("model.layers.") == std::string::npos) {
            size_t next_dot = info.name.find('.', canon_layer_pos + 7);
            if (next_dot != std::string::npos) {
                try {
                    size_t l_idx = std::stoul(info.name.substr(canon_layer_pos + 7, next_dot - (canon_layer_pos + 7)));
                    if (l_idx > max_layer_idx) max_layer_idx = l_idx;
                    found_any_layer = true;
                } catch (...) {}
            }
        }

        // Register canonical aliases
        register_aliases(info.name, dt, shape, mapped_tensor_ptr);
    }

    // Weight tying fallback: if output.weight / lm_head is not present, alias to token_embd
    auto tv_out = tier_mgr_->get_tensor_view("output.weight");
    if (!tv_out) tv_out = tier_mgr_->get_tensor_view("lm_head");
    auto tv_emb = tier_mgr_->get_tensor_view("token_embd.weight");
    if (!tv_emb) tv_emb = tier_mgr_->get_tensor_view("token_embd");
    if (!tv_out && tv_emb) {
        tier_mgr_->register_parameter_mapped("output.weight", tv_emb->dtype, tv_emb->shape, tv_emb->host_ptr);
        tier_mgr_->register_parameter_mapped("lm_head", tv_emb->dtype, tv_emb->shape, tv_emb->host_ptr);
    }

    // Infer any missing architecture dimensions from tensor metadata
    if (found_any_layer && metadata_.num_hidden_layers == 0) {
        metadata_.num_hidden_layers = static_cast<uint32_t>(max_layer_idx + 1);
    }
    if (tv_emb) {
        if (metadata_.hidden_size == 0 && tv_emb->shape.dims.size() >= 2) {
            metadata_.hidden_size = static_cast<uint32_t>(std::min(tv_emb->shape.dims[0], tv_emb->shape.dims[1]));
        }
        if (metadata_.vocab_size == 0 && tv_emb->shape.dims.size() >= 2) {
            metadata_.vocab_size = static_cast<uint32_t>(std::max(tv_emb->shape.dims[0], tv_emb->shape.dims[1]));
        }
    }
    if (metadata_.num_attention_heads == 0 && metadata_.hidden_size > 0) {
        metadata_.num_attention_heads = static_cast<uint32_t>(metadata_.hidden_size / 64);
        if (metadata_.num_attention_heads == 0) metadata_.num_attention_heads = 4;
    }
    if (metadata_.num_key_value_heads == 0) {
        metadata_.num_key_value_heads = metadata_.num_attention_heads;
    }
    if (metadata_.intermediate_size == 0 && metadata_.hidden_size > 0) {
        metadata_.intermediate_size = metadata_.hidden_size * 2;
    }

    std::cout << "[UniversalModelLoader] Registered " << loaded_tensors_.size() 
              << " GGUF parameters into Tier 1 Host RAM via zero-copy mmap ("
              << metadata_.num_hidden_layers << " layers, hidden=" 
              << metadata_.hidden_size << ", heads=" 
              << metadata_.num_attention_heads << ", kv_heads="
              << metadata_.num_key_value_heads << ", vocab=" 
              << metadata_.vocab_size << ")." << std::endl;

    vocab_view_.is_mapped = !vocab_view_.tokens.empty();
    metadata_.architecture_family = ModelMetadata::normalize_architecture_family(metadata_.architecture);
    if (metadata_.architecture_family == "minimax") {
        metadata_.is_hybrid_linear_attn = true;
    }
    metadata_.is_loaded = true;
    return NexusStatus::SUCCESS;
}

NexusStatus UniversalModelLoader::load_pytorch_bin(const std::string& filepath) {
    std::cout << "[UniversalModelLoader] Loading PyTorch binary model: " << filepath << std::endl;
    // Mock sample weights registered for PyTorch bin
    std::vector<std::string> pt_tensors = {
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.input_layernorm.weight",
        "model.norm.weight",
        "lm_head.weight"
    };

    for (const auto& name : pt_tensors) {
        TensorShape shape;
        shape.dims = { 4096, 4096 };
        tier_mgr_->register_parameter(name, DataType::FP16, shape, nullptr);
        loaded_tensors_.push_back(name);
    }
    return NexusStatus::SUCCESS;
}

NexusStatus UniversalModelLoader::load_onnx(const std::string& filepath) {
    std::cout << "[UniversalModelLoader] Loading ONNX model graph: " << filepath << std::endl;
    TensorShape shape;
    shape.dims = { 32000, 4096 };
    tier_mgr_->register_parameter("onnx::lm_head.weight", DataType::FP32, shape, nullptr);
    loaded_tensors_.push_back("onnx::lm_head.weight");
    return NexusStatus::SUCCESS;
}

} // namespace nexus
