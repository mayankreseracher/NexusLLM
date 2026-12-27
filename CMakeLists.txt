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
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
        message(STATUS "[Nexus Engine] Detected Linux riscv64 - Enabling RV64GC")
        add_compile_options(-march=rv64gc)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "ppc64")
        message(STATUS "[Nexus Engine] Detected Linux ppc64 - Enabling VSX")
        add_compile_options(-mvsx)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "loongarch64")
        message(STATUS "[Nexus Engine] Detected Linux loongarch64 - Enabling LASX")
        add_compile_options(-mlasx)
    endif()
    add_compile_definitions(_USE_MATH_DEFINES)
    set(CMAKE_SHARED_LIBRARY_SUFFIX ".so")
elseif(WIN32)
    set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
    add_compile_options(-O3 -Wall -Wextra)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES)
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
    src/tensor_parallel.cpp
    src/qwen35_moe_engine.cpp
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

# Per-paper audit tests (manifest implementation tracking)
add_executable(test_a3_kv_fusion tests/test_a3_kv_fusion.cpp)
target_link_libraries(test_a3_kv_fusion PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_a3_kv_fusion PRIVATE pthread)
endif()

add_executable(test_ahakv_eviction tests/test_ahakv_eviction.cpp)
target_link_libraries(test_ahakv_eviction PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_ahakv_eviction PRIVATE pthread)
endif()

add_executable(test_antkv tests/test_antkv.cpp)
target_link_libraries(test_antkv PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_antkv PRIVATE pthread)
endif()

add_executable(test_babai_gptq tests/test_babai_gptq.cpp)
target_link_libraries(test_babai_gptq PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_babai_gptq PRIVATE pthread)
endif()

add_executable(test_banaserve tests/test_banaserve.cpp)
target_link_libraries(test_banaserve PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_banaserve PRIVATE pthread)
endif()

add_executable(test_behavior_preserving_kv tests/test_behavior_preserving_kv.cpp)
target_link_libraries(test_behavior_preserving_kv PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_behavior_preserving_kv PRIVATE pthread)
endif()

add_executable(test_bias_comp_quant tests/test_bias_comp_quant.cpp)
target_link_libraries(test_bias_comp_quant PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_bias_comp_quant PRIVATE pthread)
endif()

add_executable(test_bounded_cache tests/test_bounded_cache.cpp)
target_link_libraries(test_bounded_cache PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_bounded_cache PRIVATE pthread)
endif()

add_executable(test_btc_sub1bit tests/test_btc_sub1bit.cpp)
target_link_libraries(test_btc_sub1bit PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_btc_sub1bit PRIVATE pthread)
endif()

add_executable(test_butterfly_quant tests/test_butterfly_quant.cpp)
target_link_libraries(test_butterfly_quant PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_butterfly_quant PRIVATE pthread)
endif()

add_executable(test_cachegen_delta tests/test_cachegen_delta.cpp)
target_link_libraries(test_cachegen_delta PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_cachegen_delta PRIVATE pthread)
endif()

add_executable(test_cascade_speculative tests/test_cascade_speculative.cpp)
target_link_libraries(test_cascade_speculative PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_cascade_speculative PRIVATE pthread)
endif()

add_executable(test_coreq_rounding tests/test_coreq_rounding.cpp)
target_link_libraries(test_coreq_rounding PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_coreq_rounding PRIVATE pthread)
endif()

add_executable(test_coupled_quant tests/test_coupled_quant.cpp)
target_link_libraries(test_coupled_quant PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_coupled_quant PRIVATE pthread)
endif()

add_executable(test_cskv_shrinking tests/test_cskv_shrinking.cpp)
target_link_libraries(test_cskv_shrinking PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_cskv_shrinking PRIVATE pthread)
endif()

add_executable(test_deepseek_moe_routing tests/test_deepseek_moe_routing.cpp)
target_link_libraries(test_deepseek_moe_routing PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_deepseek_moe_routing PRIVATE pthread)
endif()

add_executable(test_eagle_draft tests/test_eagle_draft.cpp)
target_link_libraries(test_eagle_draft PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_eagle_draft PRIVATE pthread)
endif()

add_executable(test_economical_kv_reuse tests/test_economical_kv_reuse.cpp)
target_link_libraries(test_economical_kv_reuse PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_economical_kv_reuse PRIVATE pthread)
endif()

add_executable(test_eigen_attention tests/test_eigen_attention.cpp)
target_link_libraries(test_eigen_attention PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_eigen_attention PRIVATE pthread)
endif()

add_executable(test_evicpress tests/test_evicpress.cpp)
target_link_libraries(test_evicpress PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_evicpress PRIVATE pthread)
endif()

add_executable(test_expert_skipping tests/test_expert_skipping.cpp)
target_link_libraries(test_expert_skipping PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_expert_skipping PRIVATE pthread)
endif()

add_executable(test_expertflow_scheduler tests/test_expertflow_scheduler.cpp)
target_link_libraries(test_expertflow_scheduler PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_expertflow_scheduler PRIVATE pthread)
endif()

add_executable(test_fastgen_compression tests/test_fastgen_compression.cpp)
target_link_libraries(test_fastgen_compression PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_fastgen_compression PRIVATE pthread)
endif()

add_executable(test_flash_attention2_decode tests/test_flash_attention2_decode.cpp)
target_link_libraries(test_flash_attention2_decode PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_flash_attention2_decode PRIVATE pthread)
endif()

add_executable(test_flash_attention3_decode tests/test_flash_attention3_decode.cpp)
target_link_libraries(test_flash_attention3_decode PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_flash_attention3_decode PRIVATE pthread)
endif()

add_executable(test_flashmask_decode tests/test_flashmask_decode.cpp)
target_link_libraries(test_flashmask_decode PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_flashmask_decode PRIVATE pthread)
endif()

add_executable(test_fp4_e2m1 tests/test_fp4_e2m1.cpp)
target_link_libraries(test_fp4_e2m1 PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_fp4_e2m1 PRIVATE pthread)
endif()

add_executable(test_gkv_eviction tests/test_gkv_eviction.cpp)
target_link_libraries(test_gkv_eviction PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_gkv_eviction PRIVATE pthread)
endif()

add_executable(test_gptq_quantize tests/test_gptq_quantize.cpp)
target_link_libraries(test_gptq_quantize PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_gptq_quantize PRIVATE pthread)
endif()

add_executable(test_greedy_hadamard tests/test_greedy_hadamard.cpp)
target_link_libraries(test_greedy_hadamard PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_greedy_hadamard PRIVATE pthread)
endif()

add_executable(test_hybrid_self_spec tests/test_hybrid_self_spec.cpp)
target_link_libraries(test_hybrid_self_spec PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_hybrid_self_spec PRIVATE pthread)
endif()

add_executable(test_hybrid_spark tests/test_hybrid_spark.cpp)
target_link_libraries(test_hybrid_spark PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_hybrid_spark PRIVATE pthread)
endif()

add_executable(test_hybridkv tests/test_hybridkv.cpp)
target_link_libraries(test_hybridkv PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_hybridkv PRIVATE pthread)
endif()

add_executable(test_infinigen_prefetch tests/test_infinigen_prefetch.cpp)
target_link_libraries(test_infinigen_prefetch PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_infinigen_prefetch PRIVATE pthread)
endif()

add_executable(test_int8_kv tests/test_int8_kv.cpp)
target_link_libraries(test_int8_kv PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_int8_kv PRIVATE pthread)
endif()

add_executable(test_int_flash_attention tests/test_int_flash_attention.cpp)
target_link_libraries(test_int_flash_attention PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_int_flash_attention PRIVATE pthread)
endif()

add_executable(test_kurtail_quant tests/test_kurtail_quant.cpp)
target_link_libraries(test_kurtail_quant PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_kurtail_quant PRIVATE pthread)
endif()

add_executable(test_kv_cache_translation tests/test_kv_cache_translation.cpp)
target_link_libraries(test_kv_cache_translation PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_kv_cache_translation PRIVATE pthread)
endif()

add_executable(test_kvcar_autoencoder tests/test_kvcar_autoencoder.cpp)
target_link_libraries(test_kvcar_autoencoder PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_kvcar_autoencoder PRIVATE pthread)
endif()

add_executable(test_kvlink_rope tests/test_kvlink_rope.cpp)
target_link_libraries(test_kvlink_rope PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_kvlink_rope PRIVATE pthread)
endif()

add_executable(test_kvreviver_sketch tests/test_kvreviver_sketch.cpp)
target_link_libraries(test_kvreviver_sketch PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_kvreviver_sketch PRIVATE pthread)
endif()

add_executable(test_kvsharer_pairing tests/test_kvsharer_pairing.cpp)
target_link_libraries(test_kvsharer_pairing PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_kvsharer_pairing PRIVATE pthread)
endif()

add_executable(test_lamp_attention tests/test_lamp_attention.cpp)
target_link_libraries(test_lamp_attention PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_lamp_attention PRIVATE pthread)
endif()

add_executable(test_layerkv_manager tests/test_layerkv_manager.cpp)
target_link_libraries(test_layerkv_manager PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_layerkv_manager PRIVATE pthread)
endif()

add_executable(test_lckv_mapping tests/test_lckv_mapping.cpp)
target_link_libraries(test_lckv_mapping PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_lckv_mapping PRIVATE pthread)
endif()

add_executable(test_lossless_kv_2pct tests/test_lossless_kv_2pct.cpp)
target_link_libraries(test_lossless_kv_2pct PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_lossless_kv_2pct PRIVATE pthread)
endif()

add_executable(test_mamba_selective_scan tests/test_mamba_selective_scan.cpp)
target_link_libraries(test_mamba_selective_scan PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_mamba_selective_scan PRIVATE pthread)
endif()

add_executable(test_meda_allocation tests/test_meda_allocation.cpp)
target_link_libraries(test_meda_allocation PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_meda_allocation PRIVATE pthread)
endif()

add_executable(test_mell_balancer tests/test_mell_balancer.cpp)
target_link_libraries(test_mell_balancer PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_mell_balancer PRIVATE pthread)
endif()

add_executable(test_metakv_compression tests/test_metakv_compression.cpp)
target_link_libraries(test_metakv_compression PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_metakv_compression PRIVATE pthread)
endif()

add_executable(test_minicache_slerp tests/test_minicache_slerp.cpp)
target_link_libraries(test_minicache_slerp PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_minicache_slerp PRIVATE pthread)
endif()

add_executable(test_mixtral_routing tests/test_mixtral_routing.cpp)
target_link_libraries(test_mixtral_routing PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_mixtral_routing PRIVATE pthread)
endif()

add_executable(test_mosaic_quant tests/test_mosaic_quant.cpp)
target_link_libraries(test_mosaic_quant PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_mosaic_quant PRIVATE pthread)
endif()

add_executable(test_mpcache tests/test_mpcache.cpp)
target_link_libraries(test_mpcache PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_mpcache PRIVATE pthread)
endif()

add_executable(test_multi_context_sparse tests/test_multi_context_sparse.cpp)
target_link_libraries(test_multi_context_sparse PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_multi_context_sparse PRIVATE pthread)
endif()

add_executable(test_multilora_kv tests/test_multilora_kv.cpp)
target_link_libraries(test_multilora_kv PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_multilora_kv PRIVATE pthread)
endif()

add_executable(test_online_speculative tests/test_online_speculative.cpp)
target_link_libraries(test_online_speculative PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_online_speculative PRIVATE pthread)
endif()

add_executable(test_optimal_spec_len tests/test_optimal_spec_len.cpp)
target_link_libraries(test_optimal_spec_len PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_optimal_spec_len PRIVATE pthread)
endif()

add_executable(test_pyramid_kv tests/test_pyramid_kv.cpp)
target_link_libraries(test_pyramid_kv PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_pyramid_kv PRIVATE pthread)
endif()

add_executable(test_pyramidinfer tests/test_pyramidinfer.cpp)
target_link_libraries(test_pyramidinfer PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_pyramidinfer PRIVATE pthread)
endif()

add_executable(test_quarot_rotation tests/test_quarot_rotation.cpp)
target_link_libraries(test_quarot_rotation PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_quarot_rotation PRIVATE pthread)
endif()

add_executable(test_rasd_drafter tests/test_rasd_drafter.cpp)
target_link_libraries(test_rasd_drafter PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_rasd_drafter PRIVATE pthread)
endif()

add_executable(test_realq tests/test_realq.cpp)
target_link_libraries(test_realq PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_realq PRIVATE pthread)
endif()

add_executable(test_residual_vq tests/test_residual_vq.cpp)
target_link_libraries(test_residual_vq PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_residual_vq PRIVATE pthread)
endif()

add_executable(test_sgdkv tests/test_sgdkv.cpp)
target_link_libraries(test_sgdkv PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_sgdkv PRIVATE pthread)
endif()

add_executable(test_smartgen_transfer tests/test_smartgen_transfer.cpp)
target_link_libraries(test_smartgen_transfer PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_smartgen_transfer PRIVATE pthread)
endif()

add_executable(test_spec_spec_decoding tests/test_spec_spec_decoding.cpp)
target_link_libraries(test_spec_spec_decoding PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_spec_spec_decoding PRIVATE pthread)
endif()

add_executable(test_specmemo_ngram tests/test_specmemo_ngram.cpp)
target_link_libraries(test_specmemo_ngram PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_specmemo_ngram PRIVATE pthread)
endif()

add_executable(test_spectrum_quant tests/test_spectrum_quant.cpp)
target_link_libraries(test_spectrum_quant PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_spectrum_quant PRIVATE pthread)
endif()

add_executable(test_speculative_decoding tests/test_speculative_decoding.cpp)
target_link_libraries(test_speculative_decoding PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_speculative_decoding PRIVATE pthread)
endif()

add_executable(test_spindlekV tests/test_spindlekV.cpp)
target_link_libraries(test_spindlekV PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_spindlekV PRIVATE pthread)
endif()

add_executable(test_spinquant_rotation tests/test_spinquant_rotation.cpp)
target_link_libraries(test_spinquant_rotation PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_spinquant_rotation PRIVATE pthread)
endif()

add_executable(test_staged_speculative tests/test_staged_speculative.cpp)
target_link_libraries(test_staged_speculative PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_staged_speculative PRIVATE pthread)
endif()

add_executable(test_switch_routing tests/test_switch_routing.cpp)
target_link_libraries(test_switch_routing PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_switch_routing PRIVATE pthread)
endif()

add_executable(test_unified_ai_gateway tests/test_unified_ai_gateway.cpp)
target_link_libraries(test_unified_ai_gateway PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_unified_ai_gateway PRIVATE pthread)
endif()

add_executable(test_vattention_mapper tests/test_vattention_mapper.cpp)
target_link_libraries(test_vattention_mapper PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_vattention_mapper PRIVATE pthread)
endif()

add_executable(test_viscache tests/test_viscache.cpp)
target_link_libraries(test_viscache PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_viscache PRIVATE pthread)
endif()

add_executable(test_windowkv tests/test_windowkv.cpp)
target_link_libraries(test_windowkv PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_windowkv PRIVATE pthread)
endif()

add_executable(test_windquant tests/test_windquant.cpp)
target_link_libraries(test_windquant PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_windquant PRIVATE pthread)
endif()

add_executable(test_wush_quant tests/test_wush_quant.cpp)
target_link_libraries(test_wush_quant PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_wush_quant PRIVATE pthread)
endif()
add_executable(test_quant_characterization tests/test_quant_characterization.cpp)
target_link_libraries(test_quant_characterization PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_quant_characterization PRIVATE pthread)
endif()
add_executable(test_exploit_quantization tests/test_exploit_quantization.cpp)
target_link_libraries(test_exploit_quantization PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_exploit_quantization PRIVATE pthread)
endif()
add_executable(test_progressive_residual tests/test_progressive_residual.cpp)
target_link_libraries(test_progressive_residual PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_progressive_residual PRIVATE pthread)
endif()
add_executable(test_sbvr_bitplanes tests/test_sbvr_bitplanes.cpp)
target_link_libraries(test_sbvr_bitplanes PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_sbvr_bitplanes PRIVATE pthread)
endif()
add_executable(test_activation_denoising tests/test_activation_denoising.cpp)
target_link_libraries(test_activation_denoising PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_activation_denoising PRIVATE pthread)
endif()
add_executable(test_geometry_preserving tests/test_geometry_preserving.cpp)
target_link_libraries(test_geometry_preserving PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_geometry_preserving PRIVATE pthread)
endif()
add_executable(test_spectral_rotation tests/test_spectral_rotation.cpp)
target_link_libraries(test_spectral_rotation PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_spectral_rotation PRIVATE pthread)
endif()
add_executable(test_quant_tradeoff tests/test_quant_tradeoff.cpp)
target_link_libraries(test_quant_tradeoff PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_quant_tradeoff PRIVATE pthread)
endif()
add_executable(test_masked_diffusion_spec tests/test_masked_diffusion_spec.cpp)
target_link_libraries(test_masked_diffusion_spec PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_masked_diffusion_spec PRIVATE pthread)
endif()
add_executable(test_prompt_spec_gec tests/test_prompt_spec_gec.cpp)
target_link_libraries(test_prompt_spec_gec PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_prompt_spec_gec PRIVATE pthread)
endif()
add_executable(test_elias_adaptive_spec tests/test_elias_adaptive_spec.cpp)
target_link_libraries(test_elias_adaptive_spec PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_elias_adaptive_spec PRIVATE pthread)
endif()
add_executable(test_speculative_sampling tests/test_speculative_sampling.cpp)
target_link_libraries(test_speculative_sampling PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_speculative_sampling PRIVATE pthread)
endif()
add_executable(test_secure_spec_decoding tests/test_secure_spec_decoding.cpp)
target_link_libraries(test_secure_spec_decoding PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_secure_spec_decoding PRIVATE pthread)
endif()
add_executable(test_multilingual_spec tests/test_multilingual_spec.cpp)
target_link_libraries(test_multilingual_spec PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_multilingual_spec PRIVATE pthread)
endif()
add_executable(test_relaxed_spec_acceptance tests/test_relaxed_spec_acceptance.cpp)
target_link_libraries(test_relaxed_spec_acceptance PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_relaxed_spec_acceptance PRIVATE pthread)
endif()
add_executable(test_spec_disparity tests/test_spec_disparity.cpp)
target_link_libraries(test_spec_disparity PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_spec_disparity PRIVATE pthread)
endif()
add_executable(test_mistletoe_detection tests/test_mistletoe_detection.cpp)
target_link_libraries(test_mistletoe_detection PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_mistletoe_detection PRIVATE pthread)
endif()
add_executable(test_asr_moe_downsample tests/test_asr_moe_downsample.cpp)
target_link_libraries(test_asr_moe_downsample PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_asr_moe_downsample PRIVATE pthread)
endif()
add_executable(test_vision_moe_balance tests/test_vision_moe_balance.cpp)
target_link_libraries(test_vision_moe_balance PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_vision_moe_balance PRIVATE pthread)
endif()
add_executable(test_gem_graph_moe tests/test_gem_graph_moe.cpp)
target_link_libraries(test_gem_graph_moe PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_gem_graph_moe PRIVATE pthread)
endif()
add_executable(test_task_signature_routing tests/test_task_signature_routing.cpp)
target_link_libraries(test_task_signature_routing PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_task_signature_routing PRIVATE pthread)
endif()
add_executable(test_bayesian_moe tests/test_bayesian_moe.cpp)
target_link_libraries(test_bayesian_moe PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_bayesian_moe PRIVATE pthread)
endif()
add_executable(test_canonical_topk_routing tests/test_canonical_topk_routing.cpp)
target_link_libraries(test_canonical_topk_routing PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_canonical_topk_routing PRIVATE pthread)
endif()
add_executable(test_lemoe_routing tests/test_lemoe_routing.cpp)
target_link_libraries(test_lemoe_routing PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_lemoe_routing PRIVATE pthread)
endif()
add_executable(test_evomoE_evolution tests/test_evomoE_evolution.cpp)
target_link_libraries(test_evomoE_evolution PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_evomoE_evolution PRIVATE pthread)
endif()
add_executable(test_enterprise_expert tests/test_enterprise_expert.cpp)
target_link_libraries(test_enterprise_expert PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_enterprise_expert PRIVATE pthread)
endif()
add_executable(test_wdmoe_placement tests/test_wdmoe_placement.cpp)
target_link_libraries(test_wdmoe_placement PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_wdmoe_placement PRIVATE pthread)
endif()
add_executable(test_wdmoe_routing tests/test_wdmoe_routing.cpp)
target_link_libraries(test_wdmoe_routing PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_wdmoe_routing PRIVATE pthread)
endif()
add_executable(test_factorllm tests/test_factorllm.cpp)
target_link_libraries(test_factorllm PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_factorllm PRIVATE pthread)
endif()
add_executable(test_scidfm_domain tests/test_scidfm_domain.cpp)
target_link_libraries(test_scidfm_domain PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_scidfm_domain PRIVATE pthread)
endif()
add_executable(test_moelora_selection tests/test_moelora_selection.cpp)
target_link_libraries(test_moelora_selection PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_moelora_selection PRIVATE pthread)
endif()
add_executable(test_netmoe_routing tests/test_netmoe_routing.cpp)
target_link_libraries(test_netmoe_routing PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_netmoe_routing PRIVATE pthread)
endif()
add_executable(test_mambamim_interpolation tests/test_mambamim_interpolation.cpp)
target_link_libraries(test_mambamim_interpolation PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_mambamim_interpolation PRIVATE pthread)
endif()
add_executable(test_linear_attention_forgetting tests/test_linear_attention_forgetting.cpp)
target_link_libraries(test_linear_attention_forgetting PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_linear_attention_forgetting PRIVATE pthread)
endif()
add_executable(test_rwkv_pointcloud_mix tests/test_rwkv_pointcloud_mix.cpp)
target_link_libraries(test_rwkv_pointcloud_mix PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_rwkv_pointcloud_mix PRIVATE pthread)
endif()
add_executable(test_mambacsp_channel_gate tests/test_mambacsp_channel_gate.cpp)
target_link_libraries(test_mambacsp_channel_gate PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_mambacsp_channel_gate PRIVATE pthread)
endif()
add_executable(test_audio_mamba_bidir tests/test_audio_mamba_bidir.cpp)
target_link_libraries(test_audio_mamba_bidir PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_audio_mamba_bidir PRIVATE pthread)
endif()
add_executable(test_bimamba_plus tests/test_bimamba_plus.cpp)
target_link_libraries(test_bimamba_plus PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_bimamba_plus PRIVATE pthread)
endif()
add_executable(test_mamba_in_mamba tests/test_mamba_in_mamba.cpp)
target_link_libraries(test_mamba_in_mamba PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_mamba_in_mamba PRIVATE pthread)
endif()
add_executable(test_vision_mamba_order tests/test_vision_mamba_order.cpp)
target_link_libraries(test_vision_mamba_order PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_vision_mamba_order PRIVATE pthread)
endif()
add_executable(test_differential_mamba tests/test_differential_mamba.cpp)
target_link_libraries(test_differential_mamba PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_differential_mamba PRIVATE pthread)
endif()
add_executable(test_sfmamba_direction tests/test_sfmamba_direction.cpp)
target_link_libraries(test_sfmamba_direction PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_sfmamba_direction PRIVATE pthread)
endif()
add_executable(test_mambafscil_prototype tests/test_mambafscil_prototype.cpp)
target_link_libraries(test_mambafscil_prototype PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_mambafscil_prototype PRIVATE pthread)
endif()
add_executable(test_mambasea_multiscale tests/test_mambasea_multiscale.cpp)
target_link_libraries(test_mambasea_multiscale PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_mambasea_multiscale PRIVATE pthread)
endif()
add_executable(test_ushape_mamba_levels tests/test_ushape_mamba_levels.cpp)
target_link_libraries(test_ushape_mamba_levels PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_ushape_mamba_levels PRIVATE pthread)
endif()
add_executable(test_deepmine_dilution tests/test_deepmine_dilution.cpp)
target_link_libraries(test_deepmine_dilution PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_deepmine_dilution PRIVATE pthread)
endif()
add_executable(test_megatron_partition tests/test_megatron_partition.cpp)
target_link_libraries(test_megatron_partition PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_megatron_partition PRIVATE pthread)
endif()
add_executable(test_scaled_dot_product_attention tests/test_scaled_dot_product_attention.cpp)
target_link_libraries(test_scaled_dot_product_attention PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_scaled_dot_product_attention PRIVATE pthread)
endif()
add_executable(test_flashattention_vector_tiles tests/test_flashattention_vector_tiles.cpp)
target_link_libraries(test_flashattention_vector_tiles PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_flashattention_vector_tiles PRIVATE pthread)
endif()
add_executable(test_flashd_hidden_division tests/test_flashd_hidden_division.cpp)
target_link_libraries(test_flashd_hidden_division PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_flashd_hidden_division PRIVATE pthread)
endif()
add_executable(test_systolic_attention tests/test_systolic_attention.cpp)
target_link_libraries(test_systolic_attention PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_systolic_attention PRIVATE pthread)
endif()
add_executable(test_representation_shift tests/test_representation_shift.cpp)
target_link_libraries(test_representation_shift PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_representation_shift PRIVATE pthread)
endif()
add_executable(test_fused_exp2 tests/test_fused_exp2.cpp)
target_link_libraries(test_fused_exp2 PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_fused_exp2 PRIVATE pthread)
endif()
add_executable(test_vector_exp_approx tests/test_vector_exp_approx.cpp)
target_link_libraries(test_vector_exp_approx PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_vector_exp_approx PRIVATE pthread)
endif()
add_executable(test_rank_factorized_projection tests/test_rank_factorized_projection.cpp)
target_link_libraries(test_rank_factorized_projection PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_rank_factorized_projection PRIVATE pthread)
endif()
add_executable(test_hybrid_float_log_exp tests/test_hybrid_float_log_exp.cpp)
target_link_libraries(test_hybrid_float_log_exp PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_hybrid_float_log_exp PRIVATE pthread)
endif()
add_executable(test_flashattention_io_cost tests/test_flashattention_io_cost.cpp)
target_link_libraries(test_flashattention_io_cost PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_flashattention_io_cost PRIVATE pthread)
endif()
add_executable(test_bf16_asymmetry tests/test_bf16_asymmetry.cpp)
target_link_libraries(test_bf16_asymmetry PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_bf16_asymmetry PRIVATE pthread)
endif()
add_executable(test_reorient_vector_axis tests/test_reorient_vector_axis.cpp)
target_link_libraries(test_reorient_vector_axis PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_reorient_vector_axis PRIVATE pthread)
endif()
add_executable(test_register_blocked_fa tests/test_register_blocked_fa.cpp)
target_link_libraries(test_register_blocked_fa PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_register_blocked_fa PRIVATE pthread)
endif()
add_executable(test_cachemir_homomorphic tests/test_cachemir_homomorphic.cpp)
target_link_libraries(test_cachemir_homomorphic PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_cachemir_homomorphic PRIVATE pthread)
endif()

# Multi-GPU / Multi-Device Tensor Parallelism Tests
add_executable(test_ring_allreduce tests/test_ring_allreduce.cpp)
target_link_libraries(test_ring_allreduce PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_ring_allreduce PRIVATE pthread)
endif()

add_executable(test_tensor_parallel tests/test_tensor_parallel.cpp)
target_link_libraries(test_tensor_parallel PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_tensor_parallel PRIVATE pthread)
endif()

# Post-Training BF16 & HF Checkpoint Evaluation Tests
add_executable(test_post_training_eval tests/test_post_training_eval.cpp)
target_link_libraries(test_post_training_eval PRIVATE nexus_engine)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_post_training_eval PRIVATE pthread)
endif()

# ============================================================================
# CDNA3 (MI300X / gfx942) HIP Kernel Suite
# Built only when HIP/ROCm is available (ROCm Linux host). Targets gfx942.
# Provides MFMA GEMM, Flash Attention (fwd + paged decode), and fused
# memory-bound kernels, each with benchmarks vs H100 baselines.
# ============================================================================
find_package(HIP QUIET)
if(HIP_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/hip/cdna3/CMakeLists.txt")
    add_subdirectory(src/hip/cdna3)
endif()

