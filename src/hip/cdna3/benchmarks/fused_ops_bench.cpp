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
#include <vector>
#include <cmath>

#include "cdna3_fused_ops.h"

using namespace nexus::cdna3;

int main(int argc, char** argv) {
    int num_elements = 1 << 20;  // 1M elements
    int hidden_dim = 4096;
    if (argc >= 3) {
        num_elements = std::atoi(argv[1]);
        hidden_dim = std::atoi(argv[2]);
    }

    std::cout << "=== CDNA3 Fused Memory-Bound Kernels Benchmark ===" << std::endl;
    std::cout << "Elements: " << num_elements << ", hidden_dim: " << hidden_dim << std::endl;

    hipSetDevice(0);
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    std::cout << "Device: " << prop.name << std::endl;

    size_t bytes = num_elements * sizeof(__hip_bfloat16);
    __hip_bfloat16 *d_x, *d_res, *d_w, *d_y;
    hipMalloc(&d_x, bytes); hipMalloc(&d_res, bytes);
    hipMalloc(&d_w, hidden_dim * sizeof(__hip_bfloat16)); hipMalloc(&d_y, bytes);

    std::vector<__hip_bfloat16> h_x(num_elements), h_res(num_elements), h_w(hidden_dim);
    for (auto& v : h_x) v = __float2bfloat16(0.5f);
    for (auto& v : h_res) v = __float2bfloat16(0.1f);
    for (auto& v : h_w) v = __float2bfloat16(1.0f);

    hipMemcpy(d_x, h_x.data(), bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_res, h_res.data(), bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_w, h_w.data(), hidden_dim * sizeof(__hip_bfloat16), hipMemcpyHostToDevice);

    float eps = 1e-5f;

    // Warmup
    for (int i = 0; i < 5; ++i)
        launch_rmsnorm_residual(d_x, d_res, d_w, d_y, num_elements, hidden_dim, eps, 0);
    hipDeviceSynchronize();

    hipEvent_t start, stop;
    hipEventCreate(&start); hipEventCreate(&stop);

    double best_ms = 1e18;
    int iterations = 50;
    for (int i = 0; i < iterations; ++i) {
        hipEventRecord(start);
        launch_rmsnorm_residual(d_x, d_res, d_w, d_y, num_elements, hidden_dim, eps, 0);
        hipEventRecord(stop);
        hipEventSynchronize(stop);
        float ms;
        hipEventElapsedTime(&ms, start, stop);
        best_ms = fmin(best_ms, static_cast<double>(ms));
    }

    // Bandwidth: read x + read residual + read weight(hidden_dim only once) + write y
    // Approx: 3 * num_elements * sizeof(__hip_bfloat16) per element stream
    double bytes_moved = 3.0 * num_elements * sizeof(__hip_bfloat16) + hidden_dim * sizeof(__hip_bfloat16);
    double bw_gbps = bytes_moved / best_ms / 1e6;

    double h100_bw = 3300.0;  // H100 HBM3 bandwidth GB/s
    double mi300x_bw = 5300.0;
    double speedup_vs_h100 = bw_gbps / h100_bw;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Best time: " << best_ms << " ms" << std::endl;
    std::cout << "Bandwidth: " << bw_gbps << " GB/s (HBM3: 5300 GB/s)" << std::endl
              << "Utilization: " << bw_gbps / mi300x_bw * 100.0 << "%" << std::endl;
    std::cout << "Speedup vs H100 (3300 GB/s): " << speedup_vs_h100 << "x" << std::endl;
    std::cout << "Target: ~1.6x speedup vs H100" << std::endl;

    FILE* f = fopen("src/hip/cdna3/results/fused_ops_results.txt", "w");
    if (f) {
        fprintf(f, "=== CDNA3 Fused Ops Results ===\n");
        fprintf(f, "Elements: %d, hidden_dim: %d\n", num_elements, hidden_dim);
        fprintf(f, "Best time: %.4f ms\n", best_ms);
        fprintf(f, "Bandwidth: %.2f GB/s\n", bw_gbps);
        fprintf(f, "Utilization: %.2f%%\n", bw_gbps / mi300x_bw * 100.0);
        fprintf(f, "Speedup vs H100: %.2fx\n", speedup_vs_h100);
        fclose(f);
    }

    hipEventDestroy(start); hipEventDestroy(stop);
    hipFree(d_x); hipFree(d_res); hipFree(d_w); hipFree(d_y);
    return 0;
}
