#include "detokenizer.hpp"
#include "model_loader.hpp"
#include "memory_tier.hpp"

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace nexus;

namespace {

std::vector<int32_t> parse_generated_token_ids(const std::string& json_path) {
    std::ifstream f(json_path);
    assert(f.is_open() && "Failed to open generated JSON artifact");

    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();

    const size_t key_pos = text.find("\"generated_token_ids\"");
    assert(key_pos != std::string::npos && "Missing generated_token_ids in JSON");

    const size_t arr_open = text.find('[', key_pos);
    const size_t arr_close = text.find(']', arr_open);
    assert(arr_open != std::string::npos && arr_close != std::string::npos);

    std::vector<int32_t> ids;
    std::stringstream arr_ss(text.substr(arr_open + 1, arr_close - arr_open - 1));
    std::string item;
    while (std::getline(arr_ss, item, ',')) {
        size_t first = item.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        size_t last = item.find_last_not_of(" \t\r\n");
        ids.push_back(std::stoi(item.substr(first, last - first + 1)));
    }
    return ids;
}

void run_synthetic_unit_tests() {
    std::cout << "[Unit Test 1/2] Synthetic byte-fallback, GPT-2, SentencePiece, and OOB lookup...\n";

    // Static buffers to back zero-copy string_views in GgufVocabView
    static const char kTok0[] = "Generate";
    static const char kTok1[] = "\xC4\xA0kernels";     // U+0120 + "kernels"
    static const char kTok2[] = "\xC4\x8A";            // U+010A ('\n')
    static const char kTok3[] = "\xC2\xA1";            // U+00A1 -> raw byte 0xA1 (lone invalid UTF-8)
    static const char kTok4[] = "\xC4\x80";            // U+0100 -> raw byte 0x00 (NUL)
    static const char kTok5[] = "<0x0a>";              // explicit hex byte-fallback string
    static const char kTok6[] = "<|im_end|>";          // CONTROL
    static const char kTok7[] = "\xE2\x96\x81Hello";   // SentencePiece word boundary

    const int32_t types_gpt2[7] = {1, 1, 1, 1, 1, 6, 3};
    GgufVocabView gpt2_vocab;
    gpt2_vocab.tokenizer_model = "gpt2";
    gpt2_vocab.tokens = {kTok0, kTok1, kTok2, kTok3, kTok4, kTok5, kTok6};
    gpt2_vocab.token_types_raw = reinterpret_cast<const uint8_t*>(types_gpt2);
    gpt2_vocab.token_types_count = 7;
    gpt2_vocab.token_type_elem_size = sizeof(int32_t);
    gpt2_vocab.is_mapped = true;

    GgufDetokenizer detok_gpt2(gpt2_vocab);
    assert(detok_gpt2.is_ready());
    assert(detok_gpt2.vocab_size() == 7);
    assert(detok_gpt2.decode_token(0) == "Generate");
    assert(detok_gpt2.decode_token(1) == " kernels");
    assert(detok_gpt2.decode_token(2) == "\n");
    assert(detok_gpt2.decode_token(3) == "<0xA1>");
    assert(detok_gpt2.decode_token(4) == "<0x00>");
    assert(detok_gpt2.decode_token(5) == "<0x0A>");
    assert(detok_gpt2.decode_token(6) == "<|im_end|>");
    assert(detok_gpt2.decode_token(-1) == "<oob:-1>");
    assert(detok_gpt2.decode_token(99) == "<oob:99>");
    assert(detok_gpt2.decode({0, 1, 2, 3, 5}) == "Generate kernels\n<0xA1><0x0A>");

    const int32_t types_spm[2] = {1, 6};
    GgufVocabView spm_vocab;
    spm_vocab.tokenizer_model = "llama";
    spm_vocab.tokens = {kTok7, kTok5};
    spm_vocab.token_types_raw = reinterpret_cast<const uint8_t*>(types_spm);
    spm_vocab.token_types_count = 2;
    spm_vocab.token_type_elem_size = sizeof(int32_t);
    spm_vocab.is_mapped = true;

    GgufDetokenizer detok_spm(spm_vocab);
    assert(detok_spm.decode_token(0) == " Hello");
    assert(detok_spm.decode_token(1) == "<0x0A>");

    std::cout << "  [PASS] Synthetic detokenizer unit checks passed.\n\n";
}

} // namespace

int main(int argc, char* argv[]) {
    const char* env_model = std::getenv("NEXUS_MODEL_PATH");
    std::string model_path = env_model ? env_model : "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf";
    std::string run1_json_path = "benchmarks/results/P5-kernel-C0-run1.json";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--json" && i + 1 < argc) run1_json_path = argv[++i];
    }

    std::cout << "=================================================================\n";
    std::cout << " Phase 6 T1: Lookup-Only GGUF Detokenizer Verification\n";
    std::cout << "=================================================================\n\n";

    run_synthetic_unit_tests();

    std::cout << "[Real GGUF Test 2/2] Memory-mapping GGUF and verifying vocab...\n";
    auto tier_mgr = std::make_shared<MemoryTierManager>(2048, 16384);
    UniversalModelLoader loader(tier_mgr);
    NexusStatus status = loader.load_gguf(model_path);
    assert(status == NexusStatus::SUCCESS && "Failed to mmap real GGUF checkpoint");

    GgufDetokenizer detok(loader);
    const GgufVocabView& vocab = loader.get_vocab_view();
    assert(detok.is_ready());
    assert(vocab.is_mapped);
    assert(vocab.tokens.size() == 248320);
    assert(vocab.tokenizer_model == "gpt2");

    std::cout << "  - tokenizer.ggml.model:  " << vocab.tokenizer_model << "\n";
    std::cout << "  - tokenizer.ggml.pre:    " << vocab.tokenizer_pre << "\n";
    std::cout << "  - tokenizer.ggml.tokens: " << detok.vocab_size() << " entries (zero-copy mmap)\n";
    std::cout << "  - bos / eos / pad IDs:   " << vocab.bos_token_id << " / "
              << vocab.eos_token_id << " / " << vocab.padding_token_id << "\n\n";

    // Gate 1: Maintainer llama-tokenize known-good anchors
    const std::vector<std::pair<int32_t, std::string>> anchors = {
        {30097, "Generate"},
        {61369, " kernels"},
        {303,   " in"},
        {13,    "."},
        {14791, " AI"},
    };

    std::cout << "[Gate 1] Known-good anchor verification:\n";
    for (const auto& anchor : anchors) {
        std::string actual = detok.decode_token(anchor.first);
        std::string_view raw = detok.raw_piece(anchor.first);
        bool match = (actual == anchor.second);
        std::cout << "  - ID " << anchor.first
                  << " | raw=\"" << raw << "\""
                  << " | decoded=\"" << actual << "\""
                  << " | expected=\"" << anchor.second << "\""
                  << " -> " << (match ? "EXACT_MATCH" : "MISMATCH") << "\n";
        assert(match && "Anchor token decode mismatch!");
    }
    std::cout << "  [PASS] All 5 anchors decode identically.\n\n";

    // Gate 2: Real GGUF byte-fallback & special token checks
    std::cout << "[Gate 2] Real GGUF byte-fallback & special token checks:\n";
    assert(detok.decode_token(94) == "<0xA1>");
    assert(detok.decode_token(188) == "<0x00>");
    assert(detok.decode_token(220) == " ");
    assert(detok.decode_token(198) == "\n");
    assert(detok.decode_token(248044) == "<|endoftext|>");
    assert(detok.decode_token(248068) == "<think>");
    std::cout << "  - ID 94 (0xA1 lone byte)   -> " << detok.decode_token(94) << "\n";
    std::cout << "  - ID 188 (0x00 NUL byte)   -> " << detok.decode_token(188) << "\n";
    std::cout << "  - ID 248044 (CONTROL)      -> " << detok.decode_token(248044) << "\n";
    std::cout << "  - ID 248068 (USER_DEFINED) -> " << detok.decode_token(248068) << "\n";
    std::cout << "  [PASS] Byte-fallback <0xNN> & control token rules verified.\n\n";

    // Gate 3: Prompt P5-kernel roundtrip verification
    const std::vector<int32_t> prompt_ids = {
        30097, 61369, 5158, 303, 351, 364, 4162, 14791, 3983, 383,
        6973, 11436, 13, 79091, 279, 16484, 25899, 11, 1179, 3300,
        799, 16338, 351, 9705, 3010, 321, 1528, 1141, 30800, 13
    };
    const std::string expected_prompt =
        "Generate kernels written in C for running AI models on limited hardware. "
        "Explain the constraints briefly, then provide one compact C kernel example "
        "and state its assumptions.";
    std::string decoded_prompt = detok.decode(prompt_ids);
    assert(decoded_prompt == expected_prompt && "P5-kernel prompt roundtrip mismatch!");
    std::cout << "[Gate 3] P5-kernel Prompt (30 tokens) decoded:\n  \"" << decoded_prompt << "\"\n";
    std::cout << "  [PASS] Exact 30-token prompt roundtrip verified.\n\n";

    // Gate 4: Detokenize benchmarks/results/P5-kernel-C0-run1.json
    std::vector<int32_t> gen_ids = parse_generated_token_ids(run1_json_path);
    assert(!gen_ids.empty() && "No generated_token_ids found");

    std::cout << "[Gate 4] Detokenizing " << run1_json_path
              << " (" << gen_ids.size() << " tokens):\n";

    std::map<int32_t, size_t> freq;
    for (int32_t id : gen_ids) freq[id]++;
    std::cout << "  Unique token IDs (" << freq.size() << "):\n";
    for (const auto& kv : freq) {
        std::cout << "    - ID " << kv.first
                  << " (count=" << kv.second
                  << ", type=" << detok.token_type(kv.first)
                  << ", raw=\"" << detok.raw_piece(kv.first) << "\""
                  << ") -> \"" << detok.decode_token(kv.first) << "\"\n";
    }

    std::string full_text = detok.decode(gen_ids);
    std::cout << "\n[DETOKENIZED_TEXT_BEGIN]\n" << full_text << "\n[DETOKENIZED_TEXT_END]\n";
    std::cout << "\n[STATUS] DETOKENIZER_VERIFIED\n";
    return 0;
}
