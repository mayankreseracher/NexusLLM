#include "nexus_abi.h"
#include "model_loader.hpp"
#include "quantization.hpp"
#include "transformer_ops.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace nexus;

#define NEXUS_CHECK(cond)                                                     \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__             \
                      << " failed: " << #cond << std::endl;                   \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

struct TensorBlob {
    std::string name;
    std::vector<size_t> shape;
    std::vector<uint16_t> bf16_data;
};

static std::vector<uint16_t> to_bf16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        out[i] = QuantizationKernel::fp32_to_bf16(src[i]);
    }
    return out;
}

static void write_safetensors_file(
    const fs::path& out_path,
    const std::vector<TensorBlob>& blobs,
    bool reverse_json_field_order
) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < blobs.size(); ++i) {
        if (i > 0) hdr << ",";
        uint64_t nbytes = static_cast<uint64_t>(blobs[i].bf16_data.size() * sizeof(uint16_t));
        uint64_t end_off = offset + nbytes;
        hdr << "\"" << blobs[i].name << "\":{";
        std::ostringstream shape_ss;
        shape_ss << "[";
        for (size_t d = 0; d < blobs[i].shape.size(); ++d) {
            if (d > 0) shape_ss << ",";
            shape_ss << blobs[i].shape[d];
        }
        shape_ss << "]";
        if (reverse_json_field_order) {
            hdr << "\"data_offsets\":[" << offset << "," << end_off << "],"
                << "\"shape\":" << shape_ss.str() << ","
                << "\"dtype\":\"BF16\"";
        } else {
            hdr << "\"dtype\":\"BF16\","
                << "\"shape\":" << shape_ss.str() << ","
                << "\"data_offsets\":[" << offset << "," << end_off << "]";
        }
        hdr << "}";
        offset = end_off;
    }
    hdr << "}";
    std::string hdr_str = hdr.str();
    uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

    std::ofstream f(out_path, std::ios::binary);
    NEXUS_CHECK(f.is_open());
    f.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    for (const auto& b : blobs) {
        f.write(reinterpret_cast<const char*>(b.bf16_data.data()),
                static_cast<std::streamsize>(b.bf16_data.size() * sizeof(uint16_t)));
    }
}

static std::vector<float> make_det_vec(size_t n, uint32_t seed, float scale) {
    std::vector<float> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        float u = static_cast<float>((s >> 8) & 0xFFFF) / 32768.0f - 1.0f;
        v[i] = u * scale;
    }
    return v;
}

static void test_bf16_kernels() {
    const size_t rows = 11;
    const size_t cols = 135; // Exercises both AVX2 8-wide loop and scalar tail
    std::vector<float> w_fp32 = make_det_vec(rows * cols, 77u, 0.5f);
    std::vector<float> x = make_det_vec(cols, 99u, 0.5f);
    std::vector<uint16_t> w_bf16 = to_bf16_vec(w_fp32);

    std::vector<float> w_rt(rows * cols);
    for (size_t i = 0; i < w_rt.size(); ++i) {
        w_rt[i] = QuantizationKernel::bf16_to_fp32(w_bf16[i]);
    }

    std::vector<float> y_ref(rows, 0.0f);
    std::vector<float> y_bf16(rows, 0.0f);
    TransformerOps::matmul_vec_dispatch(w_rt.data(), DataType::FP32, x.data(), y_ref.data(), rows, cols);
    TransformerOps::matmul_vec_dispatch(w_bf16.data(), DataType::BF16, x.data(), y_bf16.data(), rows, cols);

    for (size_t r = 0; r < rows; ++r) {
        NEXUS_CHECK(std::fabs(y_ref[r] - y_bf16[r]) < 1e-4f);
    }

    std::vector<float> norm_w_f = make_det_vec(cols, 13u, 1.0f);
    std::vector<uint16_t> norm_w_bf16 = to_bf16_vec(norm_w_f);
    std::vector<float> norm_w_rt(cols);
    for (size_t i = 0; i < cols; ++i) norm_w_rt[i] = QuantizationKernel::bf16_to_fp32(norm_w_bf16[i]);

    std::vector<float> out_ref(cols, 0.0f), out_bf16(cols, 0.0f);
    TransformerOps::rmsnorm(x.data(), norm_w_rt.data(), DataType::FP32, out_ref.data(), cols, 1e-5f);
    TransformerOps::rmsnorm(x.data(), norm_w_bf16.data(), DataType::BF16, out_bf16.data(), cols, 1e-5f);
    for (size_t i = 0; i < cols; ++i) {
        NEXUS_CHECK(std::fabs(out_ref[i] - out_bf16[i]) < 1e-5f);
    }
    std::cout << "  [OK] Test 1: BF16 fused GEMV + RMSNorm kernels match exact reference" << std::endl;
}

static fs::path create_test_hf_checkpoint_dir() {
    fs::path dir = fs::temp_directory_path() / "nexus_test_hf_bf16_ckpt";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    const uint32_t vocab = 64;
    const uint32_t hidden = 128;
    const uint32_t inter = 256;
    const uint32_t layers = 2;
    const uint32_t heads = 4;
    const uint32_t kv_heads = 2;
    const uint32_t head_dim = hidden / heads;

    {
        std::ofstream cfg(dir / "config.json");
        cfg << "{\n"
            << "  \"model_type\": \"llama\",\n"
            << "  \"architectures\": [\"LlamaForCausalLM\"],\n"
            << "  \"vocab_size\": " << vocab << ",\n"
            << "  \"hidden_size\": " << hidden << ",\n"
            << "  \"intermediate_size\": " << inter << ",\n"
            << "  \"num_hidden_layers\": " << layers << ",\n"
            << "  \"num_attention_heads\": " << heads << ",\n"
            << "  \"num_key_value_heads\": " << kv_heads << ",\n"
            << "  \"max_position_embeddings\": 512,\n"
            << "  \"rms_norm_eps\": 1e-5,\n"
            << "  \"rope_theta\": 10000.0\n"
            << "}\n";
    }

    std::vector<TensorBlob> shard1;
    std::vector<TensorBlob> shard2;

    shard1.push_back({ "model.embed_tokens.weight", {vocab, hidden}, to_bf16_vec(make_det_vec(vocab * hidden, 101u, 0.2f)) });
    for (uint32_t l = 0; l < layers; ++l) {
        std::string p = "model.layers." + std::to_string(l) + ".";
        uint32_t s = 200u + l * 31u;
        auto& dst = (l == 0) ? shard1 : shard2;
        dst.push_back({ p + "input_layernorm.weight", {hidden}, to_bf16_vec(std::vector<float>(hidden, 1.0f)) });
        dst.push_back({ p + "self_attn.q_proj.weight", {hidden, hidden}, to_bf16_vec(make_det_vec(hidden * hidden, s + 1, 0.08f)) });
        dst.push_back({ p + "self_attn.k_proj.weight", {kv_heads * head_dim, hidden}, to_bf16_vec(make_det_vec(kv_heads * head_dim * hidden, s + 2, 0.08f)) });
        dst.push_back({ p + "self_attn.v_proj.weight", {kv_heads * head_dim, hidden}, to_bf16_vec(make_det_vec(kv_heads * head_dim * hidden, s + 3, 0.08f)) });
        dst.push_back({ p + "self_attn.o_proj.weight", {hidden, hidden}, to_bf16_vec(make_det_vec(hidden * hidden, s + 4, 0.08f)) });
        dst.push_back({ p + "post_attention_layernorm.weight", {hidden}, to_bf16_vec(std::vector<float>(hidden, 1.0f)) });
        dst.push_back({ p + "mlp.gate_proj.weight", {inter, hidden}, to_bf16_vec(make_det_vec(inter * hidden, s + 5, 0.08f)) });
        dst.push_back({ p + "mlp.up_proj.weight", {inter, hidden}, to_bf16_vec(make_det_vec(inter * hidden, s + 6, 0.08f)) });
        dst.push_back({ p + "mlp.down_proj.weight", {hidden, inter}, to_bf16_vec(make_det_vec(hidden * inter, s + 7, 0.08f)) });
    }
    shard2.push_back({ "model.norm.weight", {hidden}, to_bf16_vec(std::vector<float>(hidden, 1.0f)) });
    shard2.push_back({ "lm_head.weight", {vocab, hidden}, to_bf16_vec(make_det_vec(vocab * hidden, 909u, 0.2f)) });

    write_safetensors_file(dir / "model-00001-of-00002.safetensors", shard1, false);
    // Test out-of-order JSON fields ("data_offsets" before "dtype") on shard 2!
    write_safetensors_file(dir / "model-00002-of-00002.safetensors", shard2, true);

    {
        std::ofstream idx(dir / "model.safetensors.index.json");
        idx << "{\n  \"metadata\": {\"total_size\": 12345},\n  \"weight_map\": {\n";
        bool first = true;
        for (const auto& b : shard1) {
            if (!first) idx << ",\n";
            idx << "    \"" << b.name << "\": \"model-00001-of-00002.safetensors\"";
            first = false;
        }
        for (const auto& b : shard2) {
            idx << ",\n    \"" << b.name << "\": \"model-00002-of-00002.safetensors\"";
        }
        idx << "\n  }\n}\n";
    }
    return dir;
}

static void test_hf_checkpoint_eval_and_tp_parity() {
    fs::path ckpt_dir = create_test_hf_checkpoint_dir();

    // Direct loader verification
    auto tier = std::make_shared<MemoryTierManager>(64ULL * 1024 * 1024, 256ULL * 1024 * 1024);
    UniversalModelLoader loader(tier);
    NEXUS_CHECK(loader.load_model(ckpt_dir.string()) == NexusStatus::SUCCESS);
    const auto& meta = loader.get_metadata();
    NEXUS_CHECK(meta.is_loaded);
    NEXUS_CHECK(meta.hidden_size == 128);
    NEXUS_CHECK(meta.intermediate_size == 256);
    NEXUS_CHECK(meta.num_hidden_layers == 2);
    NEXUS_CHECK(meta.num_attention_heads == 4);
    NEXUS_CHECK(meta.num_key_value_heads == 2);
    NEXUS_CHECK(meta.vocab_size == 64);
    auto* tv_q = tier->get_tensor_view("layers.0.wq");
    NEXUS_CHECK(tv_q != nullptr && tv_q->dtype == DataType::BF16);
    NEXUS_CHECK(tv_q->shape.dims.size() == 2 && tv_q->shape.dims[0] == 128 && tv_q->shape.dims[1] == 128);

    // End-to-end C ABI loading, eval_sequence_nll, and TP=2 parity
    NexusEngineHandle eng = nexus_create_engine(32ULL * 1024 * 1024, 128ULL * 1024 * 1024, 128);
    NEXUS_CHECK(eng != nullptr);
    NEXUS_CHECK(nexus_load_model_auto(eng, ckpt_dir.string().c_str()) == 0);
    NEXUS_CHECK(nexus_get_vocab_size(eng) == 64);
    NEXUS_CHECK(std::string(nexus_get_model_architecture(eng)) == "llama");
    NEXUS_CHECK(nexus_get_loaded_tensor_count(eng) == 21);

    std::vector<int32_t> tokens = { 2, 11, 25, 37, 51, 9 };
    NexusEvalStats st1{};
    std::vector<float> logits1(64, 0.0f);
    NEXUS_CHECK(nexus_eval_sequence_nll(eng, tokens.data(), tokens.size(), &st1, logits1.data(), logits1.size()) == 0);
    NEXUS_CHECK(st1.num_scored_tokens == tokens.size() - 1);
    NEXUS_CHECK(st1.mean_nll > 0.0 && std::isfinite(st1.perplexity));
    NEXUS_CHECK(std::fabs(st1.perplexity - std::exp(st1.mean_nll)) < 1e-6);
    NEXUS_CHECK(st1.top1_matches <= st1.top5_matches && st1.top5_matches <= st1.num_scored_tokens);

    std::vector<float> fetched(64, 0.0f);
    NEXUS_CHECK(nexus_get_last_logits(eng, fetched.data(), fetched.size()) == 64);
    for (size_t i = 0; i < 64; ++i) {
        NEXUS_CHECK(std::fabs(fetched[i] - logits1[i]) < 1e-6f);
    }

    int32_t gen1[6] = {0};
    NexusGenTiming tm1{};
    NEXUS_CHECK(nexus_generate_tokens(eng, tokens.data(), 4, 5, 0.0f, -1, gen1, &tm1) == 5);
    NEXUS_CHECK(tm1.generated_count == 5 && tm1.ttft_ms >= 0.0 && tm1.total_ms >= tm1.ttft_ms);

    // Enable TP=2 on the loaded GQA BF16 HF checkpoint and verify exact NLL + generation parity
    NEXUS_CHECK(nexus_enable_tensor_parallel(eng, 2, "auto") == 0);
    NexusEvalStats st2{};
    std::vector<float> logits2(64, 0.0f);
    NEXUS_CHECK(nexus_eval_sequence_nll(eng, tokens.data(), tokens.size(), &st2, logits2.data(), logits2.size()) == 0);
    NEXUS_CHECK(std::fabs(st1.mean_nll - st2.mean_nll) < 1e-4);
    NEXUS_CHECK(std::fabs(st1.perplexity - st2.perplexity) < 1e-3);
    NEXUS_CHECK(st1.top1_matches == st2.top1_matches);
    for (size_t i = 0; i < 64; ++i) {
        NEXUS_CHECK(std::fabs(logits1[i] - logits2[i]) < 1e-4f);
    }

    int32_t gen2[6] = {0};
    NexusGenTiming tm2{};
    NEXUS_CHECK(nexus_generate_tokens(eng, tokens.data(), 4, 5, 0.0f, -1, gen2, &tm2) == 5);
    for (int i = 0; i < 5; ++i) {
        NEXUS_CHECK(gen1[i] == gen2[i]);
    }

    nexus_destroy_engine(eng);
    std::error_code ec;
    fs::remove_all(ckpt_dir, ec);
    std::cout << "  [OK] Test 2: Sharded HF BF16 checkpoint loader, NLL/PPL eval, and TP=2 parity verified" << std::endl;
}

int main() {
    std::cout << "[Test] NexusLLM Post-Training Evaluation & BF16 Suite..." << std::endl;
    test_bf16_kernels();
    test_hf_checkpoint_eval_and_tp_parity();
    std::cout << "[PASS] All Post-Training Evaluation tests passed!" << std::endl;
    return 0;
}
