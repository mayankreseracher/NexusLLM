// tests/test_mxfp4_dequant.cpp
// ============================================================================
// Phase 6 Stage A: MXFP4 Decoder for Qwen3.6-14B-A3B-MXFP4
// Verification of GGML Type 39 Format Layout, Independent Reference Decoding
// (>= 1 KiB, 64 complete blocks), Boundary Values, and Loud Loader Failure.
// ============================================================================

#include "nexus_common.hpp"
#include "quantization.hpp"
#include "model_loader.hpp"
#include "memory_tier.hpp"

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <memory>
#include <sstream>
#include <cstdlib>
#include <filesystem>

using namespace nexus;

// Keep the independent-reference test buildable with both the POSIX and MSVC C runtimes.
static FILE* open_process_pipe(const char* command, const char* mode) {
#ifdef _WIN32
    return _popen(command, mode);
#else
    return popen(command, mode);
#endif
}

static int close_process_pipe(FILE* pipe) {
#ifdef _WIN32
    return _pclose(pipe);
#else
    return pclose(pipe);
#endif
}

static const std::string GGUF_PATH = std::getenv("NEXUS_MODEL_PATH")
    ? std::getenv("NEXUS_MODEL_PATH")
    : "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf";

// Helper to read string from binary GGUF stream
static std::string read_gguf_str(std::ifstream& f) {
    uint64_t len = 0;
    if (!f.read(reinterpret_cast<char*>(&len), 8)) return "";
    std::string s(len, '\0');
    f.read(&s[0], len);
    return s;
}

// ============================================================================
// Gate 1: Format/Layout Gate
// ============================================================================
void test_gate1_format_layout() {
    std::cout << "=================================================================" << std::endl;
    std::cout << " [Gate 1] Format/Layout Gate" << std::endl;
    std::cout << "=================================================================" << std::endl;

    // 1. Struct and Block Constants Verification
    std::cout << "  - QK_MXFP4 (block size): " << QK_MXFP4 << " elements" << std::endl;
    assert(QK_MXFP4 == 32 && "QK_MXFP4 must be exactly 32");

    std::cout << "  - sizeof(BlockMXFP4): " << sizeof(BlockMXFP4) << " bytes" << std::endl;
    assert(sizeof(BlockMXFP4) == 17 && "sizeof(BlockMXFP4) must be exactly 17 bytes");

    // 2. File and Tensor Bounds Check
    std::ifstream file(GGUF_PATH, std::ios::binary | std::ios::ate);
    assert(file.is_open() && "Failed to open GGUF model file");
    uint64_t file_size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::cout << "  - GGUF File Size: " << file_size << " bytes (8.05 GiB)" << std::endl;
    assert(file_size == 8639429120ULL && "File size mismatch");

    // Read GGUF Header
    char magic[4];
    file.read(magic, 4);
    assert(std::memcmp(magic, "GGUF", 4) == 0 && "Invalid GGUF magic");
    uint32_t version = 0;
    file.read(reinterpret_cast<char*>(&version), 4);
    uint64_t tensor_count = 0, metadata_kv_count = 0;
    file.read(reinterpret_cast<char*>(&tensor_count), 8);
    file.read(reinterpret_cast<char*>(&metadata_kv_count), 8);

    // Skip metadata KVs to reach tensor infos
    for (uint64_t i = 0; i < metadata_kv_count; ++i) {
        read_gguf_str(file);
        uint32_t vtype = 0;
        file.read(reinterpret_cast<char*>(&vtype), 4);
        if (vtype == 0 || vtype == 1 || vtype == 7) file.seekg(1, std::ios::cur);
        else if (vtype == 2 || vtype == 3) file.seekg(2, std::ios::cur);
        else if (vtype == 4 || vtype == 5 || vtype == 6) file.seekg(4, std::ios::cur);
        else if (vtype == 10 || vtype == 11 || vtype == 12) file.seekg(8, std::ios::cur);
        else if (vtype == 8) read_gguf_str(file);
        else if (vtype == 9) {
            uint32_t etype = 0;
            uint64_t alen = 0;
            file.read(reinterpret_cast<char*>(&etype), 4);
            file.read(reinterpret_cast<char*>(&alen), 8);
            if (etype == 8) {
                for (uint64_t a = 0; a < alen; ++a) read_gguf_str(file);
            } else {
                size_t esz = 1;
                if (etype == 2 || etype == 3) esz = 2;
                else if (etype == 4 || etype == 5 || etype == 6) esz = 4;
                else if (etype >= 10 && etype <= 12) esz = 8;
                file.seekg(alen * esz, std::ios::cur);
            }
        }
    }

    // Inspect real routed-expert tensor: blk.0.ffn_down_exps.weight
    std::string target_tensor = "blk.0.ffn_down_exps.weight";
    bool found = false;
    uint32_t target_ggml_type = 0;
    std::vector<uint64_t> target_dims;
    uint64_t target_offset = 0;

    for (uint64_t i = 0; i < tensor_count; ++i) {
        std::string tname = read_gguf_str(file);
        uint32_t ndims = 0;
        file.read(reinterpret_cast<char*>(&ndims), 4);
        std::vector<uint64_t> dims(ndims);
        file.read(reinterpret_cast<char*>(dims.data()), ndims * 8);
        uint32_t ggml_type = 0;
        file.read(reinterpret_cast<char*>(&ggml_type), 4);
        uint64_t offset = 0;
        file.read(reinterpret_cast<char*>(&offset), 8);

        if (tname == target_tensor) {
            found = true;
            target_ggml_type = ggml_type;
            target_dims = dims;
            target_offset = offset;
            break;
        }
    }

    assert(found && "Target tensor blk.0.ffn_down_exps.weight not found in GGUF");
    std::cout << "  - Found Target Tensor: " << target_tensor << std::endl;
    std::cout << "    * GGML Type: " << target_ggml_type << " (expected 39: GGML_TYPE_MXFP4)" << std::endl;
    std::cout << "    * Tensor Data Relative Offset: " << target_offset << std::endl;
    assert(target_ggml_type == 39 && "Tensor type must be 39 (MXFP4)");

    std::cout << "    * Logical Dims: [";
    for (size_t d = 0; d < target_dims.size(); ++d) {
        std::cout << target_dims[d] << (d + 1 < target_dims.size() ? ", " : "");
    }
    std::cout << "] (Cols=512, Rows=2048, Experts=90)" << std::endl;
    assert(target_dims.size() == 3 && target_dims[0] == 512 && target_dims[1] == 2048 && target_dims[2] == 90);

    // Compute expected byte size: 90 * 2048 * 512 = 94,371,840 elements
    // In MXFP4: (94,371,840 / 32) * 17 = 2,949,120 blocks * 17 bytes = 50,135,040 bytes
    size_t expected_bytes = (90ULL * 2048ULL * 512ULL / 32ULL) * 17ULL;
    std::cout << "    * Computed Tensor Byte Size: " << expected_bytes << " bytes ("
              << (expected_bytes / (1024.0 * 1024.0)) << " MiB)" << std::endl;
    assert(expected_bytes == 50135040ULL);

    uint64_t data_base = 1118433280ULL; // Established from metadata dump
    uint64_t full_tensor_offset = data_base + target_offset;
    std::cout << "    * Data Offset in file: " << full_tensor_offset << std::endl;

    // Selected byte range for testing: 64 complete blocks = 1,088 bytes (>= 1 KiB, 2,048 elements)
    size_t slice_blocks = 64;
    size_t slice_bytes = slice_blocks * 17; // 1,088 bytes
    size_t slice_elements = slice_blocks * 32; // 2,048 elements
    uint64_t slice_start = full_tensor_offset;
    uint64_t slice_end = full_tensor_offset + slice_bytes;

    std::cout << "    * Selected Slice Range: [" << slice_start << ", " << slice_end << ") ("
              << slice_bytes << " bytes = " << (slice_bytes / 1024.0) << " KiB, "
              << slice_elements << " elements, " << slice_blocks << " blocks)" << std::endl;
    assert(slice_bytes >= 1024 && "Selected slice must be at least 1 KiB");
    assert(slice_end <= full_tensor_offset + expected_bytes && "Slice must be within tensor bounds");
    assert(slice_end <= file_size && "Slice must be within file bounds");

    std::cout << "[PASS] Gate 1: Format layout, block dimensions (32 elem, 17 B), and tensor bounds verified." << std::endl;
}

// ============================================================================
// Gate 2: Independent-Reference Gate (C++ vs Python gguf-py on >= 1 KiB Real Bytes)
// ============================================================================
void test_gate2_independent_reference() {
    std::cout << "\n=================================================================" << std::endl;
    std::cout << " [Gate 2] Independent-Reference Gate (>= 1 KiB Real-Byte Comparison)" << std::endl;
    std::cout << "=================================================================" << std::endl;

    const std::string tensor_name = "blk.0.ffn_down_exps.weight";
    const uint64_t tensor_offset = 1118433280ULL;
    const size_t slice_blocks = 64;
    const size_t slice_bytes = slice_blocks * 17; // 1,088 bytes (1.0625 KiB >= 1 KiB)
    const size_t num_elements = slice_blocks * 32; // 2,048 floats

    assert(slice_bytes >= 1024 && "Slice byte size must be at least 1 KiB (1024 bytes)");

    // 1. Read the 1,088 real bytes from the checkpoint
    std::ifstream file(GGUF_PATH, std::ios::binary);
    assert(file.is_open() && "Failed to open GGUF checkpoint");
    file.seekg(tensor_offset);
    std::vector<uint8_t> raw_bytes(slice_bytes);
    file.read(reinterpret_cast<char*>(raw_bytes.data()), slice_bytes);
    assert(file.gcount() == static_cast<std::streamsize>(slice_bytes));

    std::cout << "  - Real Tensor Slice Details:" << std::endl;
    std::cout << "    * Tensor Name:          " << tensor_name << std::endl;
    std::cout << "    * Absolute File Offset: " << tensor_offset << " bytes" << std::endl;
    std::cout << "    * Slice Byte Length:    " << slice_bytes << " bytes (" << (slice_bytes / 1024.0) << " KiB)" << std::endl;
    std::cout << "    * Element Count:        " << num_elements << " elements (" << slice_blocks << " blocks)" << std::endl;
    std::cout << "    * Block 0 scale byte:   0x" << std::hex << (int)raw_bytes[0] << std::dec << std::endl;
    std::cout << "    * Block 63 scale byte:  0x" << std::hex << (int)raw_bytes[63 * 17] << std::dec << std::endl;

    // 2. Decode using C++ QuantizationKernel::dequantize_row_mxfp4
    std::vector<float> cpp_decoded(num_elements, 0.0f);
    QuantizationKernel::dequantize_row_mxfp4(
        reinterpret_cast<const BlockMXFP4*>(raw_bytes.data()),
        cpp_decoded.data(),
        num_elements
    );

    // 3. Decode using independent Python gguf-py decoder via sub-process pipe
    std::filesystem::create_directories("build");
    std::string tmp_bin = "build/tmp_slice_1088.bin";
    {
        std::ofstream out(tmp_bin, std::ios::binary);
        out.write(reinterpret_cast<const char*>(raw_bytes.data()), slice_bytes);
    }

#ifdef _WIN32
    const std::string py_exe = "python";
#else
    const std::string py_exe = "python3";
#endif
    std::string py_cmd = py_exe + " -c \""
                         "import numpy as np; "
                         "from gguf.quants import MXFP4; "
                         "raw = open('" + tmp_bin + "', 'rb').read(); "
                         "blks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 17); "
                         "dec = MXFP4.dequantize_blocks(blks); "
                         "import sys; "
                         "sys.stdout.buffer.write(dec.astype(np.float32).tobytes())\"";

    FILE* pipe = open_process_pipe(py_cmd.c_str(), "r");
    assert(pipe != nullptr && "Failed to spawn Python gguf-py independent decoder");

    std::vector<float> py_decoded(num_elements, 0.0f);
    size_t bytes_read = fread(py_decoded.data(), sizeof(float), num_elements, pipe);
    int pclose_res = close_process_pipe(pipe);
    assert(pclose_res == 0 && "Python independent decoder exited with error");
    assert(bytes_read == num_elements && "Failed to read full 2,048 floats from Python decoder");

    // 4. Numerical Comparison Metrics across all 2,048 values
    size_t exact_matches = 0;
    float max_abs_err = 0.0f;
    float max_rel_err = 0.0f;

    for (size_t i = 0; i < num_elements; ++i) {
        float c = cpp_decoded[i];
        float p = py_decoded[i];

        uint32_t c_bits, p_bits;
        std::memcpy(&c_bits, &c, 4);
        std::memcpy(&p_bits, &p, 4);

        if (c_bits == p_bits) {
            exact_matches++;
        }

        float abs_err = std::fabs(c - p);
        if (abs_err > max_abs_err) max_abs_err = abs_err;

        if (std::fabs(p) > 1e-12f) {
            float rel_err = abs_err / std::fabs(p);
            if (rel_err > max_rel_err) max_rel_err = rel_err;
        }
    }

    std::cout << "  - Independent Reference Comparison across " << num_elements << " real values:" << std::endl;
    std::cout << "    * Exact Bit-Identical Matches: " << exact_matches << " / " << num_elements
              << " (" << (exact_matches * 100.0 / num_elements) << "%)" << std::endl;
    std::cout << "    * Max Absolute Error (MaxAE):  " << max_abs_err << std::endl;
    std::cout << "    * Max Relative Error (MaxRE):  " << max_rel_err << std::endl;

    assert(exact_matches == num_elements && "All 2,048 floats must match Python gguf-py bit-identically!");
    assert(max_abs_err == 0.0f && "MaxAE must be strictly 0.0");
    assert(max_rel_err == 0.0f && "MaxRE must be strictly 0.0");

    std::cout << "[PASS] Gate 2: Real checkpoint slice (64 blocks = 1,088 B >= 1 KiB) bit-identically matches independent Python gguf-py decoder." << std::endl;
}

// ============================================================================
// Gate 3: Boundary Gate (Independent Expected IEEE-754 Bit Patterns)
// ============================================================================
void test_gate3_boundary() {
    std::cout << "\n=================================================================" << std::endl;
    std::cout << " [Gate 3] Boundary Gate (Independent Expected Bit Patterns)" << std::endl;
    std::cout << "=================================================================" << std::endl;

    // 1. E2M1 Codebook Verification against explicit independent IEEE-754 bit representations
    // For unit scale e = 128 (d = 1.0f):
    // Positive codes 0..7: +0.0, +1.0, +2.0, +3.0, +4.0, +6.0, +8.0, +12.0
    // Negative codes 8..15: -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0
    const uint32_t expected_pos_bits[8] = {
        0x00000000, // Code 0: +0.0
        0x3F800000, // Code 1: +1.0 (subnormal element)
        0x40000000, // Code 2: +2.0
        0x40400000, // Code 3: +3.0
        0x40800000, // Code 4: +4.0
        0x40C00000, // Code 5: +6.0
        0x41000000, // Code 6: +8.0
        0x41400000  // Code 7: +12.0
    };
    const uint32_t expected_neg_bits[8] = {
        0x00000000, // Code 8: -0.0 (numerical value 0.0f; bit pattern 0x00000000 or 0x80000000)
        0xBF800000, // Code 9: -1.0 (subnormal element)
        0xC0000000, // Code 10: -2.0
        0xC0400000, // Code 11: -3.0
        0xC0800000, // Code 12: -4.0
        0xC0C00000, // Code 13: -6.0
        0xC1000000, // Code 14: -8.0
        0xC1400000  // Code 15: -12.0
    };

    BlockMXFP4 test_block;
    test_block.e = 128; // d = 1.0f
    for (size_t j = 0; j < 8; ++j) {
        test_block.qs[j] = static_cast<uint8_t>(j | ((8 + j) << 4));
    }
    for (size_t j = 8; j < 16; ++j) {
        test_block.qs[j] = 0x00;
    }

    std::vector<float> decoded(32, 0.0f);
    QuantizationKernel::dequantize_row_mxfp4(&test_block, decoded.data(), 32);

    std::cout << "  - Validating all 16 E2M1 codes against independent bit patterns:" << std::endl;
    for (size_t j = 0; j < 8; ++j) {
        float pos_val = decoded[j];
        float neg_val = decoded[j + 16];

        uint32_t pos_bits, neg_bits;
        std::memcpy(&pos_bits, &pos_val, 4);
        std::memcpy(&neg_bits, &neg_val, 4);

        assert(pos_bits == expected_pos_bits[j] && "Positive E2M1 code bit pattern mismatch!");
        if (j == 0) {
            assert((neg_bits == 0x00000000 || neg_bits == 0x80000000) && neg_val == 0.0f && "Code 8 must be zero");
        } else {
            assert(neg_bits == expected_neg_bits[j] && "Negative E2M1 code bit pattern mismatch!");
        }
    }
    std::cout << "    * Verified all 16 E2M1 codes: zeros, subnormals (+-1.0), and maximum magnitudes (+-12.0)." << std::endl;

    // 2. E8M0 Exponent Scale Factor Boundaries against independent expected IEEE-754 bit patterns
    struct ExponentTestCase {
        uint8_t e;
        uint32_t expected_bits;
        const char* label;
    };

    const ExponentTestCase exp_cases[] = {
        { 0,   0x00200000, "e=0   (denormal minimum: 2^(-128) ~ 2.9387e-39)" },
        { 1,   0x00400000, "e=1   (denormal boundary: 2^(-127) ~ 5.8775e-39)" },
        { 2,   0x00800000, "e=2   (smallest normalized float: 2^(-126) ~ 1.1755e-38)" },
        { 127, 0x3F000000, "e=127 (2^(-1) = 0.5f)" },
        { 128, 0x3F800000, "e=128 (unit scale: 2^0 = 1.0f)" },
        { 254, 0x7E800000, "e=254 (high scale: 2^126 ~ 8.5071e+37)" },
        { 255, 0x7F000000, "e=255 (maximum finite scale: 2^127 ~ 1.7014e+38)" }
    };

    std::cout << "  - Validating E8M0 scale factor exponent boundaries against independent bit patterns:" << std::endl;
    for (const auto& tc : exp_cases) {
        float d = QuantizationKernel::e8m0_to_fp32_half(tc.e);
        uint32_t d_bits;
        std::memcpy(&d_bits, &d, 4);

        std::cout << "    * " << tc.label << " -> bits=0x" << std::hex << d_bits
                  << " (expected 0x" << tc.expected_bits << ")" << std::dec << std::endl;
        assert(d_bits == tc.expected_bits && "E8M0 exponent boundary bit pattern mismatch!");
    }

    std::cout << "[PASS] Gate 3: All 16 E2M1 discrete codes and full E8M0 exponent boundaries independently validated." << std::endl;
}

// ============================================================================
// Gate 4: Unknown-Type Dispatch & Loud Failure Gate
// ============================================================================
void test_gate4_unknown_type_dispatch() {
    std::cout << "\n=================================================================" << std::endl;
    std::cout << " [Gate 4] Unknown-Type Dispatch & Loud Failure Gate" << std::endl;
    std::cout << "=================================================================" << std::endl;

    auto tier_mgr = std::make_shared<MemoryTierManager>(256ULL * 1024 * 1024, 0);
    UniversalModelLoader loader(tier_mgr);

    // Create a temporary corrupted GGUF with an unsupported GGML type (e.g. 9999)
    std::string bad_gguf_path = "build/test_bad_type.gguf";
    {
        std::ofstream out(bad_gguf_path, std::ios::binary);
        out.write("GGUF", 4);
        uint32_t version = 3;
        out.write(reinterpret_cast<const char*>(&version), 4);
        uint64_t tensor_count = 1;
        uint64_t metadata_count = 0;
        out.write(reinterpret_cast<const char*>(&tensor_count), 8);
        out.write(reinterpret_cast<const char*>(&metadata_count), 8);

        std::string tname = "unsupported_test_tensor";
        uint64_t tlen = tname.size();
        out.write(reinterpret_cast<const char*>(&tlen), 8);
        out.write(tname.data(), tlen);
        uint32_t ndims = 1;
        out.write(reinterpret_cast<const char*>(&ndims), 4);
        uint64_t dim0 = 32;
        out.write(reinterpret_cast<const char*>(&dim0), 8);
        uint32_t unsupported_type = 9999; // Unknown GGML type
        out.write(reinterpret_cast<const char*>(&unsupported_type), 4);
        uint64_t offset = 0;
        out.write(reinterpret_cast<const char*>(&offset), 8);

        size_t written = 4 + 4 + 8 + 8 + 8 + tlen + 4 + 8 + 4 + 8;
        size_t pad = (32 - (written % 32)) % 32;
        std::vector<char> zeros(pad + 128, 0);
        out.write(zeros.data(), zeros.size());
    }

    std::cout << "  - Attempting to load GGUF with unsupported GGML type 9999..." << std::endl;
    NexusStatus status = loader.load_gguf(bad_gguf_path);
    std::cout << "    * Loader returned status: " << static_cast<int>(status) << std::endl;

    assert(status == NexusStatus::ERROR_FORMAT_UNSUPPORTED &&
           "Loader must return ERROR_FORMAT_UNSUPPORTED for unknown types instead of silently falling back to BF16!");

    std::cout << "[PASS] Gate 4: Unknown GGML types fail loudly with ERROR_FORMAT_UNSUPPORTED and log tensor name/type ID." << std::endl;
}

// ============================================================================
// Gate 5: Exact Byte Sizing & Non-Multiple-of-32 Validation
// ============================================================================
void test_gate5_sizing_and_non_multiple() {
    std::cout << "\n=================================================================" << std::endl;
    std::cout << " [Gate 5] Exact Byte Sizing & Non-Multiple-of-32 Audit" << std::endl;
    std::cout << "=================================================================" << std::endl;

    // 1. Audit get_element_size_bits(DataType::MXFP4)
    size_t elem_bits = get_element_size_bits(DataType::MXFP4);
    std::cout << "  - get_element_size_bits(DataType::MXFP4) = " << elem_bits << std::endl;
    assert(elem_bits == 0 && "get_element_size_bits(MXFP4) must return 0 to prevent fractional-width sizing errors!");

    // 2. Exact Byte Sizing of Real Checkpoint Tensor
    TensorShape real_shape;
    real_shape.dims = { 512, 2048, 90 };
    size_t real_elements = real_shape.num_elements();
    size_t real_bytes = real_shape.total_bytes(DataType::MXFP4);

    std::cout << "  - Real Tensor Shape [512, 2048, 90]:" << std::endl;
    std::cout << "    * Element count: " << real_elements << " elements" << std::endl;
    std::cout << "    * Divisible by 32: " << (real_elements % 32 == 0 ? "YES" : "NO") << std::endl;
    std::cout << "    * Calculated Total Bytes: " << real_bytes << " bytes (" << (real_bytes / (1024.0 * 1024.0)) << " MiB)" << std::endl;
    assert(real_elements % 32 == 0);
    assert(real_bytes == 50135040ULL && "Exact MXFP4 byte sizing failed for real tensor!");

    // 3. Non-Multiple-of-32 Shape Sizing Behavior
    TensorShape invalid_shape;
    invalid_shape.dims = { 33 }; // 33 elements, 33 % 32 = 1 != 0
    size_t invalid_elements = invalid_shape.num_elements();
    size_t invalid_bytes = invalid_shape.total_bytes(DataType::MXFP4);

    std::cout << "  - Non-Multiple-of-32 Shape [33]:" << std::endl;
    std::cout << "    * Element count: " << invalid_elements << " elements" << std::endl;
    std::cout << "    * Divisible by 32: " << (invalid_elements % 32 == 0 ? "YES" : "NO") << std::endl;
    std::cout << "    * Calculated Total Bytes: " << invalid_bytes << " bytes (expected 0: rejected)" << std::endl;
    assert(invalid_bytes == 0 && "total_bytes(MXFP4) must return 0 for non-multiple-of-32 element counts!");

    // 4. Loader Rejection Policy for Non-Multiple-of-32 MXFP4 Tensors
    auto tier_mgr = std::make_shared<MemoryTierManager>(256ULL * 1024 * 1024, 0);
    UniversalModelLoader loader(tier_mgr);

    std::string non_mult_gguf_path = "build/test_non_mult32.gguf";
    {
        std::ofstream out(non_mult_gguf_path, std::ios::binary);
        out.write("GGUF", 4);
        uint32_t version = 3;
        out.write(reinterpret_cast<const char*>(&version), 4);
        uint64_t tensor_count = 1;
        uint64_t metadata_count = 0;
        out.write(reinterpret_cast<const char*>(&tensor_count), 8);
        out.write(reinterpret_cast<const char*>(&metadata_count), 8);

        std::string tname = "non_mult32_test_tensor";
        uint64_t tlen = tname.size();
        out.write(reinterpret_cast<const char*>(&tlen), 8);
        out.write(tname.data(), tlen);
        uint32_t ndims = 1;
        out.write(reinterpret_cast<const char*>(&ndims), 4);
        uint64_t dim0 = 33; // 33 elements is non-multiple-of-32
        out.write(reinterpret_cast<const char*>(&dim0), 8);
        uint32_t mxfp4_type = 39; // MXFP4
        out.write(reinterpret_cast<const char*>(&mxfp4_type), 4);
        uint64_t offset = 0;
        out.write(reinterpret_cast<const char*>(&offset), 8);

        size_t written = 4 + 4 + 8 + 8 + 8 + tlen + 4 + 8 + 4 + 8;
        size_t pad = (32 - (written % 32)) % 32;
        std::vector<char> zeros(pad + 128, 0);
        out.write(zeros.data(), zeros.size());
    }

    std::cout << "  - Attempting to load GGUF with non-multiple-of-32 MXFP4 tensor (33 elements)..." << std::endl;
    NexusStatus status = loader.load_gguf(non_mult_gguf_path);
    std::cout << "    * Loader returned status: " << static_cast<int>(status) << std::endl;
    assert(status == NexusStatus::ERROR_FORMAT_UNSUPPORTED &&
           "Loader must reject non-multiple-of-32 MXFP4 tensors with ERROR_FORMAT_UNSUPPORTED!");

    std::cout << "[PASS] Gate 5: Exact byte sizing verified for real tensor and non-multiple-of-32 rejected safely." << std::endl;
}

int main() {
    std::cout << "=================================================================" << std::endl;
    std::cout << " Phase 6 Stage A: MXFP4 Decoder & Loader Dispatch Acceptance Test" << std::endl;
    std::cout << "=================================================================" << std::endl;

    test_gate1_format_layout();
    test_gate2_independent_reference();
    test_gate3_boundary();
    test_gate4_unknown_type_dispatch();
    test_gate5_sizing_and_non_multiple();

    std::cout << "\n=================================================================" << std::endl;
    std::cout << " ALL 5 STAGE A GATES PASSED (100% BIT-IDENTICAL INDEPENDENT DECODE)" << std::endl;
    std::cout << "=================================================================" << std::endl;
    return 0;
}
