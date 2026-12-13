/*
 * Red Panda License v1.0 (December 2026)
 * Copyright (c) 2026 Mayank (GitHub: mayankreseracher)
 * All rights reserved.
 *
 * Source-available license. See LICENSE at the repository root for full
 * terms, including restrictions on use in Restricted Regions.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <cstdlib>
#include <vector>
#include <cmath>

#include "cdna3_flash_attn.h"

using namespace nexus::cdna3;

int main(int argc, char** argv) {
    int total_q = 4096, total_k = 4096, num_heads = 32, head_dim = 128;
    if (argc >= 5) {
        total_q = std::atoi(argv[1]);
        total_k = std::atoi(argv[2]);
        num_heads = std::atoi(argv[3]);
        head_dim = std::atoi(argv[4]);
    }

    std::cout << "=== CDNA3 Flash Attention Benchmark ===" << std::endl;
    std::cout << "Q: " << total_q << ", K: " << total_k << ", heads: " << num_heads
              << ", head_dim: " << head_dim << std::endl;

    hipSetDevice(0);
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    std::cout << "Device: " << prop.name << std::endl;

    size_t Q_bytes = total_q * num_heads * head_dim * sizeof(__hip_bfloat16);
    size_t K_bytes = total_k * num_heads * head_dim * sizeof(__hip_bfloat16);
    size_t V_bytes = total_k * num_heads * head_dim * sizeof(__hip_bfloat16);
    size_t O_bytes = total_q * num_heads * head_dim * sizeof(__hip_bfloat16);

    __hip_bfloat16 *d_Q, *d_K, *d_V, *d_O;
    hipMalloc(&d_Q, Q_bytes); hipMalloc(&d_K, K_bytes);
    hipMalloc(&d_V, V_bytes); hipMalloc(&d_O, O_bytes);

    std::vector<__hip_bfloat16> h_Q(total_q * num_heads * head_dim),
                                h_K(total_k * num_heads * head_dim),
                                h_V(total_k * num_heads * head_dim);
    for (size_t i = 0; i < h_Q.size(); ++i) h_Q[i] = __float2bfloat16(0.01f);
    for (size_t i = 0; i < h_K.size(); ++i) h_K[i] = __float2bfloat16(0.01f);
    for (size_t i = 0; i < h_V.size(); ++i) h_V[i] = __float2bfloat16(0.01f);

    hipMemcpy(d_Q, h_Q.data(), Q_bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_K, h_K.data(), K_bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_V, h_V.data(), V_bytes, hipMemcpyHostToDevice);

    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    // Warmup
    for (int i = 0; i < 5; ++i)
        launch_flash_attn_forward(d_Q, d_K, d_V, d_O, total_q, total_k, num_heads, head_dim, scale, 0);
    hipDeviceSynchronize();

    // Benchmark
    hipEvent_t start, stop;
    hipEventCreate(&start); hipEventCreate(&stop);

    double best_ms = 1e18;
    int iterations = 20;
    for (int i = 0; i < iterations; ++i) {
        hipEventRecord(start);
        launch_flash_attn_forward(d_Q, d_K, d_V, d_O, total_q, total_k, num_heads, head_dim, scale, 0);
        hipEventRecord(stop);
        hipEventSynchronize(stop);
        float ms;
        hipEventElapsedTime(&ms, start, stop);
        best_ms = fmin(best_ms, static_cast<double>(ms));
    }

    // FLOPs: 2 * Q * K * head_dim per head * num_heads (QK^T + AV)
    double flops = 2.0 * total_q * total_k * head_dim * num_heads * 2.0;
    double tflops = flops / best_ms / 1e9;
    double h100_fa2 = 180000.0;  // H100 FlashAttention-2 approx tokens/sec reference
    // throughput = total_q / time
    double qps = total_q / (best_ms / 1000.0);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Best time: " << best_ms << " ms" << std::endl;
    std::cout << "Performance: " << tflops << " TFLOPS" << std::endl;
    std::cout << "Throughput: " << qps << " queries/sec (H100 FA-2 ref: " << h100_fa2 << ")" << std::endl;
    std::cout << "Ratio vs H100 FA-2: " << (qps / h100_fa2) << "x" << std::endl;

    FILE* f = fopen("src/hip/cdna3/results/flash_attn_results.txt", "w");
    if (f) {
        fprintf(f, "=== CDNA3 Flash Attention Results ===\n");
        fprintf(f, "Problem: Q=%d K=%d heads=%d head_dim=%d\n", total_q, total_k, num_heads, head_dim);
        fprintf(f, "Best time: %.4f ms\n", best_ms);
        fprintf(f, "Performance: %.2f TFLOPS\n", tflops);
        fprintf(f, "Throughput: %.0f queries/sec\n", qps);
        fclose(f);
    }

    hipEventDestroy(start); hipEventDestroy(stop);
    hipFree(d_Q); hipFree(d_K); hipFree(d_V); hipFree(d_O);
    return 0;
}
