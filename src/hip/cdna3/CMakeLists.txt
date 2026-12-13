# Red Panda License v1.0 (December 2026)
# Copyright (c) 2026 Mayank (GitHub: mayankreseracher)
# All rights reserved.
# Source-available license. See LICENSE at the repository root for full
# terms, including restrictions on use in Restricted Regions.
#
# ============================================================================
# CDNA3 HIP Kernel Suite - CMake
# Target: gfx942 (MI300X), ROCm 6.x
# Build on an ROCm Linux host:
#   mkdir build && cd build
#   cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=hipcc -DAMDGPU_TARGETS=gfx942
#   make nexus_gemm_bench nexus_flash_attn_bench nexus_fused_ops_bench
# ============================================================================

cmake_minimum_required(VERSION 3.20)
project(nexus_cdna3_kernels C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find HIP/ROCm
find_package(HIP REQUIRED)
if(NOT HIP_FOUND)
    message(FATAL_ERROR "HIP/ROCm not found. Install ROCm 6.x and set HIP_PATH.")
endif()

# Architecture: gfx942 (MI300X)
if(DEFINED AMDGPU_TARGETS)
    # Use cache/variable override
elseif(DEFINED ENV{AMDGPU_TARGETS})
    set(AMDGPU_TARGETS $ENV{AMDGPU_TARGETS})
else()
    set(AMDGPU_TARGETS "gfx942")
endif()

set(CDNA3_SRCS
    src/cdna3_gemm.cpp
    src/cdna3_flash_attn.cpp
    src/cdna3_fused_ops.cpp
    benchmarks/gemm_bench.cpp
    benchmarks/flash_attn_bench.cpp
    benchmarks/fused_ops_bench.cpp
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER MATCHES "hipcc")
    set_source_files_properties(${CDNA3_SRCS} PROPERTIES COMPILE_OPTIONS "-x;hip;--offload-arch=${AMDGPU_TARGETS}")
endif()

# -----------------------------------------------------------
# MFMA GEMM benchmark
# -----------------------------------------------------------
add_executable(nexus_gemm_bench
    src/cdna3_gemm.cpp
    benchmarks/gemm_bench.cpp
)
target_include_directories(nexus_gemm_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(nexus_gemm_bench PRIVATE -O3 -Wall -Wextra)
target_link_libraries(nexus_gemm_bench PRIVATE hip::host hip::device)
target_compile_definitions(nexus_gemm_bench PRIVATE NEXUS_CDNA3_GEMM)

# -----------------------------------------------------------
# Flash Attention benchmark
# -----------------------------------------------------------
add_executable(nexus_flash_attn_bench
    src/cdna3_flash_attn.cpp
    benchmarks/flash_attn_bench.cpp
)
target_include_directories(nexus_flash_attn_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(nexus_flash_attn_bench PRIVATE -O3 -Wall -Wextra)
target_link_libraries(nexus_flash_attn_bench PRIVATE hip::host hip::device)

# -----------------------------------------------------------
# Fused ops benchmark
# -----------------------------------------------------------
add_executable(nexus_fused_ops_bench
    src/cdna3_fused_ops.cpp
    benchmarks/fused_ops_bench.cpp
)
target_include_directories(nexus_fused_ops_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(nexus_fused_ops_bench PRIVATE -O3 -Wall -Wextra)
target_link_libraries(nexus_fused_ops_bench PRIVATE hip::host hip::device)

# -----------------------------------------------------------
# Umbrella target to build all three standalone benchmarks
# -----------------------------------------------------------
add_custom_target(nexus_cdna3_bench
    DEPENDS
        nexus_gemm_bench
        nexus_flash_attn_bench
        nexus_fused_ops_bench
)
