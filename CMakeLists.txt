cmake_minimum_required(VERSION 3.20)
project(nexus_engine C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(include)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "[Nexus Engine] OpenMP detected - Enabling Multi-Threaded Parallel Kernels")
endif()

# Architecture & OS Specific Tuning
if(MSVC)
    set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
    add_compile_options(/O2 /W3 /EHsc /arch:AVX2)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES)
elseif(APPLE)
    # macOS (Apple Silicon M-Series & Intel)
    add_compile_options(-O3 -Wall -Wextra -pthread)
    if(OpenMP_CXX_FOUND)
        add_compile_options(${OpenMP_CXX_FLAGS})
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64" OR CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
        message(STATUS "[Nexus Engine] Detected Apple Silicon (ARM64) - Enabling UMA Zero-Copy & NEON Acceleration")
        add_compile_options(-march=armv8.5-a)
    else()
        message(STATUS "[Nexus Engine] Detected macOS x86_64 - Enabling AVX2")
        add_compile_options(-mavx2 -mfma)
    endif()
    set(CMAKE_SHARED_LIBRARY_SUFFIX ".dylib")
elseif(UNIX)
    # Linux (Ubuntu, Debian, RHEL, CentOS, Rocky, Fedora, Arch, Alpine)
    add_compile_options(-O3 -Wall -Wextra -fPIC -pthread)
    if(OpenMP_CXX_FOUND)
        add_compile_options(${OpenMP_CXX_FLAGS})
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64" OR CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64")
        message(STATUS "[Nexus Engine] Detected Linux x86_64 - Enabling AVX2 & FMA")
        add_compile_options(-mavx2 -mfma)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm" OR CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
        message(STATUS "[Nexus Engine] Detected Linux aarch64 - Enabling ARM NEON")
        add_compile_options(-march=armv8-a+simd)
    endif()
    set(CMAKE_SHARED_LIBRARY_SUFFIX ".so")
endif()

# Core dynamic library
set_source_files_properties(src/dak_offload.cu PROPERTIES LANGUAGE CXX)

add_library(nexus_engine SHARED
    src/memory_tier.cpp
    src/model_loader.cpp
    src/detokenizer.cpp
    src/spec_attn.cpp
    src/louver.cpp
    src/unique_attn.cpp
    src/fast_mtp.cpp
    src/paged_cache.cpp
    src/quantization.cpp
    src/moe_router.cpp
    src/ssm_gdn.cpp
    src/transformer_engine.cpp
    src/forward_pass.cpp
    src/nexus_engine.cpp
    src/nexus_abi.cpp
    src/nexus_backend.cpp
    src/dak_offload.cu
)

target_include_directories(nexus_engine PUBLIC include)
target_compile_definitions(nexus_engine PRIVATE NEXUS_BUILD_DLL)

if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(nexus_engine PRIVATE OpenMP::OpenMP_CXX)
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(nexus_engine PRIVATE dl pthread)
endif()

# Standalone benchmark executable
add_executable(nexus_bench src/main_bench.cpp)
target_link_libraries(nexus_bench PRIVATE nexus_engine)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(nexus_bench PRIVATE OpenMP::OpenMP_CXX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(nexus_bench PRIVATE dl pthread)
endif()

# Correctness validation test
add_executable(test_paged_cache_validation tests/test_paged_cache_validation.cpp)
target_link_libraries(test_paged_cache_validation PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_paged_cache_validation PRIVATE pthread)
endif()

# Spin Indexer 128K Benchmark
add_executable(test_spin_indexer_bench tests/test_spin_indexer_bench.cpp)
target_link_libraries(test_spin_indexer_bench PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_spin_indexer_bench PRIVATE pthread)
endif()

# ESP-MTP Mask Token Validation
add_executable(test_esp_mtp_mask tests/test_esp_mtp_mask.cpp)
target_link_libraries(test_esp_mtp_mask PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_esp_mtp_mask PRIVATE pthread)
endif()

# ESP-MTP Tree Draft Validation
add_executable(test_esp_mtp_tree tests/test_esp_mtp_tree.cpp)
target_link_libraries(test_esp_mtp_tree PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_esp_mtp_tree PRIVATE pthread)
endif()

# ESP-MTP Tree Verification Validation
add_executable(test_esp_mtp_verify tests/test_esp_mtp_verify.cpp)
target_link_libraries(test_esp_mtp_verify PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_esp_mtp_verify PRIVATE pthread)
endif()

# TriAttention Pre-RoPE Variance Measurement & Eviction Validation
add_executable(test_triattention_variance tests/test_triattention_variance.cpp)
target_link_libraries(test_triattention_variance PRIVATE nexus_engine)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(test_triattention_variance PRIVATE OpenMP::OpenMP_CXX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_triattention_variance PRIVATE pthread)
endif()

# H2O Heavy-Hitter Retention Eviction Validation (arXiv:2306.14048)
add_executable(test_heavy_hitter_eviction tests/test_heavy_hitter_eviction.cpp)
target_link_libraries(test_heavy_hitter_eviction PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_heavy_hitter_eviction PRIVATE pthread)
endif()

# Quantization Fused-GEMV vs Dequantize Equivalence Audit (Bucket 2)
add_executable(test_quantization_audit tests/test_quantization_audit.cpp)
target_link_libraries(test_quantization_audit PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_quantization_audit PRIVATE pthread)
endif()

# TurboQuant Step 1: Pure Kernels & Numerics Validation
add_executable(test_turboquant_step1 tests/test_turboquant_step1.cpp)
target_link_libraries(test_turboquant_step1 PRIVATE nexus_engine)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(test_turboquant_step1 PRIVATE OpenMP::OpenMP_CXX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_turboquant_step1 PRIVATE pthread)
endif()

# TurboQuant Step 2: KVBlock Packed Storage & Dual Representation
add_executable(test_turboquant_step2 tests/test_turboquant_step2.cpp)
target_link_libraries(test_turboquant_step2 PRIVATE nexus_engine)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(test_turboquant_step2 PRIVATE OpenMP::OpenMP_CXX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_turboquant_step2 PRIVATE pthread)
endif()

# TurboQuant Step 3: Consume Packed K in Decode Attention
add_executable(test_turboquant_step3 tests/test_turboquant_step3.cpp)
target_link_libraries(test_turboquant_step3 PRIVATE nexus_engine)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(test_turboquant_step3 PRIVATE OpenMP::OpenMP_CXX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_turboquant_step3 PRIVATE pthread)
endif()

# TurboQuant Step 4: Compact KV Allocation (Drop Legacy K)
add_executable(test_turboquant_step4 tests/test_turboquant_step4.cpp)
target_link_libraries(test_turboquant_step4 PRIVATE nexus_engine)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(test_turboquant_step4 PRIVATE OpenMP::OpenMP_CXX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_turboquant_step4 PRIVATE pthread)
endif()

# Phase 6 Stage A: MXFP4 Dequantization Test
add_executable(test_mxfp4_dequant tests/test_mxfp4_dequant.cpp)
target_link_libraries(test_mxfp4_dequant PRIVATE nexus_engine)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(test_mxfp4_dequant PRIVATE OpenMP::OpenMP_CXX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_mxfp4_dequant PRIVATE pthread)
endif()

add_executable(test_attention_layer_real tests/test_attention_layer_real.cpp)
target_link_libraries(test_attention_layer_real PRIVATE nexus_engine)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(test_attention_layer_real PRIVATE OpenMP::OpenMP_CXX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_attention_layer_real PRIVATE pthread)
endif()

add_executable(test_moe_layer_real tests/test_moe_layer_real.cpp)
target_link_libraries(test_moe_layer_real PRIVATE nexus_engine)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(test_moe_layer_real PRIVATE OpenMP::OpenMP_CXX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_moe_layer_real PRIVATE pthread)
endif()

# Phase 6 Stage D: Real-weight SSM (Gated DeltaNet) layer forward test
add_executable(test_ssm_layer_real tests/test_ssm_layer_real.cpp)
target_link_libraries(test_ssm_layer_real PRIVATE nexus_engine)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(test_ssm_layer_real PRIVATE OpenMP::OpenMP_CXX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_ssm_layer_real PRIVATE pthread)
endif()

# Phase 6 Stage E: Full 40-layer forward assembly test on real weights
add_executable(test_full_model_real tests/test_full_model_real.cpp)
target_link_libraries(test_full_model_real PRIVATE nexus_engine)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(test_full_model_real PRIVATE OpenMP::OpenMP_CXX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_full_model_real PRIVATE pthread)
endif()

# Phase 6 Stage E2: Prompt-based benchmark runner
add_executable(bench_prompt_real benchmarks/bench_prompt_real.cpp)
target_link_libraries(bench_prompt_real PRIVATE nexus_engine)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_link_libraries(bench_prompt_real PRIVATE OpenMP::OpenMP_CXX)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(bench_prompt_real PRIVATE pthread)
endif()

# Phase 6 Stage E2: Independent real-byte embedding decoding test
add_executable(test_embedding_decode tests/test_embedding_decode.cpp)
target_link_libraries(test_embedding_decode PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_embedding_decode PRIVATE pthread)
endif()

# Phase 6 T1: Lookup-only GGUF detokenizer verification & run inspection
add_executable(test_detokenizer tests/test_detokenizer.cpp)
target_link_libraries(test_detokenizer PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_detokenizer PRIVATE pthread)
endif()

# Paper #4: SpecAttn (arXiv:2602.07223) verification-guided sparse speculative attention
add_executable(test_spec_attn tests/test_spec_attn.cpp)
target_link_libraries(test_spec_attn PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_spec_attn PRIVATE pthread)
endif()

# Paper #5: Louver (arXiv:2605.06763) halfspace range-search sparse indexer
add_executable(test_louver tests/test_louver.cpp)
target_link_libraries(test_louver PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_louver PRIVATE pthread)
endif()

# Paper #6: ScoutAttention (arXiv:2603.27138) CPU/GPU compute overlap
add_executable(test_scout_attention tests/test_scout_attention.cpp)
target_link_libraries(test_scout_attention PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_scout_attention PRIVATE pthread)
endif()

# Paper #8: UNIQUE (arXiv:2605.27740) training-free top-k sparse attention
add_executable(test_unique_attn tests/test_unique_attn.cpp)
target_link_libraries(test_unique_attn PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_unique_attn PRIVATE pthread)
endif()

# Paper #9: FastMTP (arXiv:2509.18362) position-shared MTP weights
add_executable(test_fast_mtp tests/test_fast_mtp.cpp)
target_link_libraries(test_fast_mtp PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_fast_mtp PRIVATE pthread)
endif()

if(APPLE)
    set_target_properties(nexus_bench PROPERTIES
        BUILD_RPATH "@loader_path"
        INSTALL_RPATH "@loader_path"
    )
    set_target_properties(test_paged_cache_validation PROPERTIES
        BUILD_RPATH "@loader_path"
        INSTALL_RPATH "@loader_path"
    )
    set_target_properties(test_spin_indexer_bench PROPERTIES
        BUILD_RPATH "@loader_path"
        INSTALL_RPATH "@loader_path"
    )
elseif(UNIX)
    set_target_properties(nexus_bench PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_paged_cache_validation PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_spin_indexer_bench PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_esp_mtp_mask PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_esp_mtp_tree PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_esp_mtp_verify PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_triattention_variance PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_heavy_hitter_eviction PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_turboquant_step1 PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_turboquant_step2 PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_turboquant_step3 PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_turboquant_step4 PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_mxfp4_dequant PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_attention_layer_real PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_moe_layer_real PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_ssm_layer_real PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_full_model_real PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(bench_prompt_real PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_embedding_decode PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_detokenizer PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_spec_attn PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_louver PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_scout_attention PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_unique_attn PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
    set_target_properties(test_fast_mtp PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
endif()
