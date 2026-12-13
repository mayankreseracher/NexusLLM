# ============================================================================
# CDNA3 HIP Kernel Suite - CMake
# Target: gfx942 (MI300X), ROCm 6.x
# Build on an ROCm Linux host:
#   mkdir build && cd build
#   cmake .. -DCMAKE_BUILD_TYPE=Release -DAMDGPU_TARGETS=gfx942
#   make nexus_gemm_bench nexus_flash_attn_bench nexus_fused_ops_bench
# ============================================================================

cmake_minimum_required(VERSION 3.20)
project(nexus_cdna3_kernels C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Find HIP/ROCm
find_package(HIP REQUIRED)
if(NOT HIP_FOUND)
    message(FATAL_ERROR "HIP/ROCm not found. Install ROCm 6.x and set HIP_PATH.")
endif()

# Architecture: gfx942 (MI300X)
if(DEFINED ENV{AMDGPU_TARGETS})
    set(AMDGPU_TARGETS $ENV{AMDGPU_TARGETS})
else()
    set(AMDGPU_TARGETS "gfx942")
endif()

set(HIP_RUNTIME_LIBRARY "rocblas")  # optional, for hipBLASLt comparison

add_compile_options(-O3 -Wall -Wextra --offload-arch=${AMDGPU_TARGETS})

# -----------------------------------------------------------
# MFMA GEMM benchmark
# -----------------------------------------------------------
add_executable(nexus_gemm_bench
    src/cdna3_gemm.cpp
    benchmarks/gemm_bench.cpp
)
target_link_libraries(nexus_gemm_bench PRIVATE hip::host hip::device)
target_compile_definitions(nexus_gemm_bench PRIVATE NEXUS_CDNA3_GEMM)

# -----------------------------------------------------------
# Flash Attention benchmark
# -----------------------------------------------------------
add_executable(nexus_flash_attn_bench
    src/cdna3_flash_attn.cpp
    benchmarks/flash_attn_bench.cpp
)
target_link_libraries(nexus_flash_attn_bench PRIVATE hip::host hip::device)

# -----------------------------------------------------------
# Fused ops benchmark
# -----------------------------------------------------------
add_executable(nexus_fused_ops_bench
    src/cdna3_fused_ops.cpp
    benchmarks/fused_ops_bench.cpp
)
target_link_libraries(nexus_fused_ops_bench PRIVATE hip::host hip::device)

# -----------------------------------------------------------
# Combined all-in-one benchmark runner
# -----------------------------------------------------------
add_executable(nexus_cdna3_bench
    benchmarks/gemm_bench.cpp
    benchmarks/flash_attn_bench.cpp
    benchmarks/fused_ops_bench.cpp
    src/cdna3_gemm.cpp
    src/cdna3_flash_attn.cpp
    src/cdna3_fused_ops.cpp
)
target_link_libraries(nexus_cdna3_bench PRIVATE hip::host hip::device)
