// Quantization audit proving tests (manifest Bucket 2: GPTQ id46 arXiv:2210.17323,
// QuaRot id47 arXiv:2404.00456, TurboQuant id48 arXiv:2504.19874).
// Property under test: every fused GEMV kernel must agree with
// dequantize-then-dot for the same packed weights, for shapes the scalar
// dequantizers accept (including cols not a multiple of the vector width and
// INT4 group sizes smaller than the vector chunk).
#include "quantization.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <cassert>

using namespace nexus;

static bool g_failed = false;
#define CHECK(cond) do { if (!(cond)) { std::cout << "  [FAIL] line " << __LINE__ << ": " #cond "\n"; g_failed = true; } } while (0)

static bool close(float a, float b, float eps = 1e-3f) {
    return std::fabs(a - b) <= eps * (1.0f + std::fabs(a) + std::fabs(b));
}

static float dot_ref(const std::vector<float>& w, const std::vector<float>& x, size_t cols) {
    float s = 0.0f;
    for (size_t i = 0; i < cols; ++i) s += w[i] * x[i];
    return s;
}

static void test_int4_row_stride_and_small_groups() {
    std::cout << "\n[Subtest 1] INT4 fused GEMV: cols%8!=0 row stride + group_size<8\n";
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const size_t rows = 3;

    for (size_t cols : {size_t(100), size_t(16), size_t(130)}) {
        for (size_t group_size : {size_t(128), size_t(32), size_t(4)}) {
            const size_t packed_cols = (cols + 7) / 8; // words actually stored per row
            const size_t groups_per_row = (cols + group_size - 1) / group_size;
            std::vector<uint32_t> packed(rows * packed_cols);
            for (auto& v : packed) v = rng();
            std::vector<float> scales(rows * groups_per_row), zeros(rows * groups_per_row);
            for (auto& s : scales) s = 0.05f + 0.05f * std::fabs(dist(rng));
            for (auto& z : zeros) z = std::fabs(dist(rng)) * 8.0f;
            std::vector<float> x(cols);
            for (auto& v : x) v = dist(rng);

            std::vector<float> y(rows, 0.0f);
            QuantizationKernel::fused_gemv_int4(packed.data(), x.data(), scales.data(), zeros.data(), &y[0], rows, cols, group_size);

            // Reference: dequantize row-by-row from the same packed layout.
            for (size_t r = 0; r < rows; ++r) {
                std::vector<float> w(cols);
                QuantizationKernel::dequantize_int4_awq(
                    packed.data() + r * packed_cols,
                    scales.data() + r * groups_per_row,
                    zeros.data() + r * groups_per_row, w.data(), cols, group_size);
                float ref = dot_ref(w, x, cols);
                if (!close(y[r], ref)) {
                    std::cout << "  MISMATCH cols=" << cols << " group=" << group_size
                              << " row=" << r << " fused=" << y[r] << " ref=" << ref << "\n";
                }
                CHECK(close(y[r], ref));
            }
        }
    }
    std::cout << "  [PASS] INT4 fused == dequantized dot for cols in {100,16,130}, groups in {128,32,4}\n";
}

static void test_q4_q8_fused_matches_dequant() {
    std::cout << "\n[Subtest 2] Q4_0/Q8_0 fused GEMV == dequantized dot\n";
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const size_t rows = 2, cols = 96; // 3 blocks of 32
    std::vector<float> x(cols);
    for (auto& v : x) v = dist(rng);

    {
        std::vector<BlockQ4_0> w(rows * (cols / 32));
        for (auto& b : w) {
            b.d = QuantizationKernel::fp32_to_fp16(0.02f + 0.01f * std::fabs(dist(rng)));
            for (auto& q : b.qs) q = static_cast<uint8_t>(rng() & 0xFF);
        }
        std::vector<float> y(rows);
        QuantizationKernel::fused_gemv_q4_0(w.data(), x.data(), y.data(), rows, cols);
        std::vector<float> wd(rows * cols);
        QuantizationKernel::dequantize_gguf_q4_0(w.data(), wd.data(), rows * (cols / 32));
        for (size_t r = 0; r < rows; ++r)
            CHECK(close(y[r], dot_ref(std::vector<float>(wd.begin() + r * cols, wd.begin() + (r + 1) * cols), x, cols)));
    }
    {
        std::vector<BlockQ8_0> w(rows * (cols / 32));
        for (auto& b : w) {
            b.d = QuantizationKernel::fp32_to_fp16(0.01f);
            for (auto& q : b.qs) q = static_cast<int8_t>(static_cast<int>(rng() % 255) - 128);
        }
        std::vector<float> y(rows);
        QuantizationKernel::fused_gemv_q8_0(w.data(), x.data(), y.data(), rows, cols);
        std::vector<float> wd(rows * cols);
        QuantizationKernel::dequantize_row_q8_0(w.data(), wd.data(), rows * cols);
        for (size_t r = 0; r < rows; ++r)
            CHECK(close(y[r], dot_ref(std::vector<float>(wd.begin() + r * cols, wd.begin() + (r + 1) * cols), x, cols)));
    }
    std::cout << "  [PASS] Q4_0/Q8_0 fused == dequantized dot\n";
}

static void test_q5k_q6k_fused_matches_dequant() {
    std::cout << "\n[Subtest 3] Q5_K/Q6_K fused GEMV == dequantized dot\n";
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const size_t rows = 2, cols = 2 * QK_K;
    std::vector<float> x(cols);
    for (auto& v : x) v = dist(rng);

    {
        std::vector<BlockQ5_K> w(rows * (cols / QK_K));
        for (auto& b : w) {
            b.d = QuantizationKernel::fp32_to_fp16(0.01f);
            b.dmin = QuantizationKernel::fp32_to_fp16(0.005f);
            for (auto& q : b.scales) q = static_cast<uint8_t>(rng() & 0xFF);
            for (auto& q : b.qh) q = static_cast<uint8_t>(rng() & 0xFF);
            for (auto& q : b.qs) q = static_cast<uint8_t>(rng() & 0xFF);
        }
        std::vector<float> y(rows);
        QuantizationKernel::fused_gemv_q5_k(w.data(), x.data(), y.data(), rows, cols);
        std::vector<float> wd(rows * cols);
        QuantizationKernel::dequantize_gguf_q5_k(w.data(), wd.data(), rows * (cols / QK_K));
        for (size_t r = 0; r < rows; ++r)
            CHECK(close(y[r], dot_ref(std::vector<float>(wd.begin() + r * cols, wd.begin() + (r + 1) * cols), x, cols)));
    }
    {
        std::vector<BlockQ6_K> w(rows * (cols / QK_K));
        for (auto& b : w) {
            b.d = QuantizationKernel::fp32_to_fp16(0.01f);
            for (auto& q : b.ql) q = static_cast<uint8_t>(rng() & 0xFF);
            for (auto& q : b.qh) q = static_cast<uint8_t>(rng() & 0xFF);
            for (auto& q : b.scales) q = static_cast<int8_t>(static_cast<int>(rng() % 64) + 1);
        }
        std::vector<float> y(rows);
        QuantizationKernel::fused_gemv_q6_k(w.data(), x.data(), y.data(), rows, cols);
        std::vector<float> wd(rows * cols);
        QuantizationKernel::dequantize_gguf_q6_k(w.data(), wd.data(), rows * (cols / QK_K));
        for (size_t r = 0; r < rows; ++r)
            CHECK(close(y[r], dot_ref(std::vector<float>(wd.begin() + r * cols, wd.begin() + (r + 1) * cols), x, cols)));
    }
    std::cout << "  [PASS] Q5_K/Q6_K fused == dequantized dot\n";
}

int main() {
    std::cout << "================================================================================\n";
    std::cout << "[Quantization Audit] fused GEMV vs dequantize equivalence (Bucket 2)\n";
    std::cout << "================================================================================\n";
    test_int4_row_stride_and_small_groups();
    test_q4_q8_fused_matches_dequant();
    test_q5k_q6k_fused_matches_dequant();
    if (g_failed) { std::cout << "\n[FAILURE] QUANTIZATION AUDIT FAILURES DETECTED\n"; return 1; }
    std::cout << "\n[SUCCESS] ALL QUANTIZATION AUDIT TESTS PASSED!\n";
    return 0;
}
