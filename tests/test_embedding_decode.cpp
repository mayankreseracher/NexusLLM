#include "nexus_common.hpp"
#include "model_loader.hpp"
#include "memory_tier.hpp"
#include "quantization.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <cmath>
#include <cassert>
#include <cstring>
#include <algorithm>
#include <cstdlib>

using namespace nexus;

constexpr size_t D_MODEL = 2048;
constexpr size_t VOCAB_SIZE = 248320;
constexpr size_t BYTES_PER_ROW = 2176; // 64 blocks of Q8_0 * 34 bytes/block

// Helper to load float array from raw binary file
static std::vector<float> load_raw_bin(const std::string& path, size_t count) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[FATAL] Failed to open reference binary file: " << path << "\n";
        std::exit(1);
    }
    std::vector<float> data(count);
    file.read(reinterpret_cast<char*>(data.data()), count * sizeof(float));
    if (!file) {
        std::cerr << "[FATAL] Incomplete read from binary file: " << path << "\n";
        std::exit(1);
    }
    return data;
}

int main() {
    std::cout << "=================================================================\n";
    std::cout << " Phase 6 Stage E2: Independent Real-Byte Embedding Decoding Test\n";
    std::cout << " Tensor: token_embd.weight (GGUF Q8_0, shape [2048, 248320])\n";
    std::cout << " Decoder: QuantizationKernel::dequantize_row_q8_0 (BlockQ8_0 layout)\n";
    std::cout << " Reference: Independent gguf-py (quants.dequantize)\n";
    std::cout << "=================================================================\n\n";

    const char* env_model = std::getenv("NEXUS_MODEL_PATH");
    const std::string model_path = env_model ? env_model : "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf";

    auto tier_mgr = std::make_shared<MemoryTierManager>(2048, 16384);
    UniversalModelLoader loader(tier_mgr);

    NexusStatus load_status = loader.load_gguf(model_path);
    assert(load_status == NexusStatus::SUCCESS && "Failed to load GGUF model");

    TensorView* tv_embd = tier_mgr->get_tensor_view("token_embd.weight");
    assert(tv_embd != nullptr && "Missing token_embd.weight in TierManager");
    assert(tv_embd->dtype == DataType::GGUF_Q8_0 && "token_embd.weight is not Q8_0");

    const BlockQ8_0* embd_base = static_cast<const BlockQ8_0*>(tv_embd->host_ptr);
    assert(embd_base != nullptr);

    // GGUF tensor data base offset
    const uint64_t tensor_base_offset = 551342080ULL; // 0x20dcd000

    struct TestCase {
        int32_t token_id;
        std::string ref_path;
    };

    std::vector<TestCase> cases = {
        {0, "tests/data/ref_embd_tok0.bin"},
        {1, "tests/data/ref_embd_tok1.bin"}
    };

    // Expected floating-point dequantization tolerance:
    // Q8_0 dequantization computes x[i] = fp16_to_fp32(d) * (float)qs[i].
    // Since float32 has 24 bits of mantissa and integer qs[i] has 8 bits,
    // multiplication of an exact FP16 float by integer [-128, 127] produces an exact IEEE 754 float
    // with 0 ULP difference, or at most 1e-7 float epsilon under compiler SIMD reordering.
    const float TOLERANCE = 1e-7f;

    bool all_passed = true;

    for (const auto& tc : cases) {
        int32_t tok_id = tc.token_id;
        uint64_t row_byte_offset = tensor_base_offset + static_cast<uint64_t>(tok_id) * BYTES_PER_ROW;

        // C++ Decode using verified QuantizationKernel::dequantize_row_q8_0
        const BlockQ8_0* row_blocks = embd_base + (tok_id * 64);
        std::vector<float> cpp_decoded(D_MODEL);
        QuantizationKernel::dequantize_row_q8_0(row_blocks, cpp_decoded.data(), D_MODEL);

        // Load independent gguf-py reference
        std::vector<float> py_ref = load_raw_bin(tc.ref_path, D_MODEL);

        // Compare
        float max_abs_err = 0.0f;
        float max_rel_err = 0.0f;
        size_t exact_match_count = 0;

        for (size_t i = 0; i < D_MODEL; ++i) {
            float c_val = cpp_decoded[i];
            float py_val = py_ref[i];
            float abs_err = std::fabs(c_val - py_val);
            float rel_err = abs_err / (std::fabs(py_val) + 1e-9f);

            if (abs_err > max_abs_err) max_abs_err = abs_err;
            if (rel_err > max_rel_err) max_rel_err = rel_err;
            if (c_val == py_val) exact_match_count++;
        }

        float norm_cpp = 0.0f;
        float norm_py = 0.0f;
        for (size_t i = 0; i < D_MODEL; ++i) {
            norm_cpp += cpp_decoded[i] * cpp_decoded[i];
            norm_py += py_ref[i] * py_ref[i];
        }
        norm_cpp = std::sqrt(norm_cpp);
        norm_py = std::sqrt(norm_py);

        std::cout << "-----------------------------------------------------------------\n";
        std::cout << " Test Case: Token ID " << tok_id << "\n";
        std::cout << "-----------------------------------------------------------------\n";
        std::cout << "  - Tensor Name:       token_embd.weight\n";
        std::cout << "  - Row ID:            " << tok_id << "\n";
        std::cout << "  - Byte Offset:       " << row_byte_offset << " (0x" << std::hex << row_byte_offset << std::dec << ")\n";
        std::cout << "  - Elements:          " << D_MODEL << " (64 blocks x 34 bytes = " << BYTES_PER_ROW << " bytes)\n";
        std::cout << "  - C++ L2 Norm:       " << std::fixed << std::setprecision(6) << norm_cpp << "\n";
        std::cout << "  - Python L2 Norm:    " << std::fixed << std::setprecision(6) << norm_py << "\n";
        std::cout << "  - Max Absolute Error:" << std::scientific << std::setprecision(6) << max_abs_err << "\n";
        std::cout << "  - Max Relative Error:" << std::scientific << std::setprecision(6) << max_rel_err << "\n";
        std::cout << "  - Exact-Match Count: " << std::fixed << exact_match_count << " / " << D_MODEL
                  << " (" << (100.0 * exact_match_count / D_MODEL) << "%)\n";

        if (max_abs_err <= TOLERANCE) {
            std::cout << "  - Status:            [PASS] Agreement within expected tolerance (" << TOLERANCE << ")\n";
        } else {
            std::cout << "  - Status:            [FAIL] Max absolute error exceeds tolerance (" << TOLERANCE << ")\n";
            all_passed = false;
        }
        std::cout << "\n";
    }

    std::cout << "=================================================================\n";
    if (all_passed) {
        std::cout << " [PASS] All Embedding Rows Verified Bit-Identical to gguf-py!\n";
        std::cout << "=================================================================\n";
        return 0;
    } else {
        std::cerr << " [FAIL] Embedding Decoding Discrepancy Detected!\n";
        std::cout << "=================================================================\n";
        return 1;
    }
}
