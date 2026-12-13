#include <hip/hip_bf16.h>
/*
 * Red Panda License v1.0 (December 2026)
 * Copyright (c) 2026 Mayank (GitHub: mayankreseracher)
 * All rights reserved.
 *
 * Source-available license. See LICENSE at the repository root for full
 * terms, including restrictions on use in Restricted Regions.
 */

#include <hip/hip_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#include "cdna3_gemm.h"

using namespace nexus::cdna3;

static void fill_bf16_random(__hip_bfloat16* ptr, int n, unsigned int seed) {
    srand(seed);
    for (int i = 0; i < n; ++i)
        ptr[i] = __float2bfloat16((rand() / static_cast<float>(RAND_MAX)) * 2.0f - 1.0f);
}

static void gemm_reference_bf16(
    const __hip_bfloat16* A, const __hip_bfloat16* B, float* C_ref,
    int M, int N, int K
) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
                sum += __bfloat162float(A[i * K + k]) * __bfloat162float(B[j * K + k]);
            C_ref[i * N + j] = sum;
        }
}

int main(int argc, char** argv) {
    int M = 4096, N = 4096, K = 4096;
    if (argc >= 4) {
        M = std::atoi(argv[1]);
        N = std::atoi(argv[2]);
        K = std::atoi(argv[3]);
    }
    int warmup = 5, iterations = 20;

    std::cout << "=== CDNA3 MFMA GEMM Benchmark (BF16) ===" << std::endl;
    std::cout << "Problem: " << M << "x" << N << "x" << K << std::endl;

    hipSetDevice(0);
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    std::cout << "Device: " << prop.name << " (" << prop.gcnArchName << ")" << std::endl;

    // Allocate A[M, K], B[N, K] (row-major transposed), C[M, N]
    size_t A_bytes = static_cast<size_t>(M) * K * sizeof(__hip_bfloat16);
    size_t B_bytes = static_cast<size_t>(N) * K * sizeof(__hip_bfloat16);
    size_t C_bytes = static_cast<size_t>(M) * N * sizeof(float);

    __hip_bfloat16 *d_A = nullptr, *d_B = nullptr;
    float *d_C = nullptr;
    hipMalloc(&d_A, A_bytes);
    hipMalloc(&d_B, B_bytes);
    hipMalloc(&d_C, C_bytes);

    std::vector<__hip_bfloat16> h_A(static_cast<size_t>(M) * K), h_B(static_cast<size_t>(N) * K);
    fill_bf16_random(h_A.data(), M * K, 1234);
    fill_bf16_random(h_B.data(), N * K, 5678);

    hipMemcpy(d_A, h_A.data(), A_bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_B, h_B.data(), B_bytes, hipMemcpyHostToDevice);

    // Warmup
    for (int i = 0; i < warmup; ++i)
        launch_mfma_gemm_bf16(d_A, d_B, d_C, M, N, K, 1.0f, 0.0f);
    hipDeviceSynchronize();

    // Reference check on small sizes
    if (M <= 256 && N <= 256 && K <= 256) {
        std::vector<float> C_gpu(static_cast<size_t>(M) * N);
        std::vector<float> C_ref(static_cast<size_t>(M) * N);
        hipMemcpy(C_gpu.data(), d_C, C_bytes, hipMemcpyDeviceToHost);
        gemm_reference_bf16(h_A.data(), h_B.data(), C_ref.data(), M, N, K);
        float max_diff = 0.0f;
        for (size_t idx = 0; idx < C_ref.size(); ++idx) {
            max_diff = std::fmax(max_diff, std::fabs(C_gpu[idx] - C_ref[idx]));
        }
        std::cout << "Reference max abs error: " << max_diff << std::endl;
    }

    // Benchmark
    hipEvent_t start, stop;
    hipEventCreate(&start);
    hipEventCreate(&stop);

    double best_ms = 1e18;
    for (int i = 0; i < iterations; ++i) {
        hipEventRecord(start);
        launch_mfma_gemm_bf16(d_A, d_B, d_C, M, N, K, 1.0f, 0.0f);
        hipEventRecord(stop);
        hipEventSynchronize(stop);
        float ms = 0.0f;
        hipEventElapsedTime(&ms, start, stop);
        best_ms = std::fmin(best_ms, static_cast<double>(ms));
    }

    // Performance
    double flops = 2.0 * M * N * K;  // BF16 MFMA: 2 FLOPs per MAC
    double tflops = flops / best_ms / 1e9;
    double peak_bf16 = 1307.0;  // MI300X BF16 peak TFLOPS
    double utilization = tflops / peak_bf16 * 100.0;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Best time: " << best_ms << " ms" << std::endl;
    std::cout << "Performance: " << tflops << " TFLOPS (BF16)" << std::endl;
    std::cout << "Peak BF16: " << peak_bf16 << " TFLOPS" << std::endl;
    std::cout << "Utilization: " << utilization << "%" << std::endl;
    std::cout << "Target: >= 80% (" << peak_bf16 * 0.8 << " TFLOPS)" << std::endl;

    // Memory bandwidth
    double bytes = static_cast<double>(A_bytes + B_bytes + C_bytes);
    double bw_gbps = bytes / best_ms / 1e6;
    std::cout << "Memory bandwidth: " << bw_gbps << " GB/s (HBM3: 5300 GB/s)" << std::endl;

    double h100_typical = 690.0;
    double speedup_vs_h100 = tflops / h100_typical;
    std::cout << "Speedup vs H100 (typical): " << speedup_vs_h100 << "x" << std::endl;

    // Save results
    FILE* f = fopen("src/hip/cdna3/results/gemm_results.txt", "w");
    if (f) {
        fprintf(f, "=== CDNA3 MFMA GEMM Results ===\n");
        fprintf(f, "Problem: %dx%dx%d BF16\n", M, N, K);
        fprintf(f, "Best time: %.3f ms\n", best_ms);
        fprintf(f, "Performance: %.2f TFLOPS\n", tflops);
        fprintf(f, "Utilization: %.2f%% (target >= 80%%)\n", utilization);
        fprintf(f, "Memory bandwidth: %.2f GB/s\n", bw_gbps);
        fprintf(f, "Speedup vs H100: %.2fx\n", speedup_vs_h100);
        fclose(f);
    }

    hipEventDestroy(start);
    hipEventDestroy(stop);
    hipFree(d_A);
    hipFree(d_B);
    hipFree(d_C);

    return 0;
}
