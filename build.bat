@echo off
setlocal EnableDelayedExpansion
echo [Build] Checking available compiler...

where zig >nul 2>nul
if %ERRORLEVEL%==0 (
    echo [Build] Compiling via Zig C++ Compiler ^(clang++ target^) with native AVX2/FMA...
    zig c++ -O3 -shared -std=c++20 -D_USE_MATH_DEFINES -Wl,--out-implib,nexus_engine.lib -Iinclude -DNEXUS_BUILD_DLL src/memory_tier.cpp src/model_loader.cpp src/detokenizer.cpp src/spec_attn.cpp src/louver.cpp src/unique_attn.cpp src/fast_mtp.cpp src/ssm_gdn.cpp src/paged_cache.cpp src/quantization.cpp src/moe_router.cpp src/transformer_engine.cpp src/forward_pass.cpp src/tensor_parallel.cpp src/qwen35_moe_engine.cpp src/nexus_engine.cpp src/nexus_abi.cpp src/nexus_backend.cpp -x c++ src/dak_offload.cu -o nexus_engine.dll
    if !ERRORLEVEL! neq 0 (
        echo [Build] Error compiling nexus_engine.dll
        exit /b !ERRORLEVEL!
    )
    copy /Y nexus_engine.dll python\nexus_llm\nexus_engine.dll >nul
    if exist build\nexus_cuda_kernels.ptx copy /Y build\nexus_cuda_kernels.ptx python\nexus_llm\nexus_cuda_kernels.ptx >nul
    zig c++ -O3 -std=c++20 -D_USE_MATH_DEFINES -Iinclude src/main_bench.cpp nexus_engine.lib -o nexus_bench.exe
    if !ERRORLEVEL! neq 0 (
        echo [Build] Error compiling nexus_bench.exe
        exit /b !ERRORLEVEL!
    )
    echo [Build] Success! Created nexus_engine.dll and nexus_bench.exe
    goto :end
)

where g++ >nul 2>nul
if %ERRORLEVEL%==0 (
    echo [Build] Compiling via MinGW g++...
    g++ -O3 -shared -std=c++20 -D_USE_MATH_DEFINES -mavx2 -mfma -Iinclude -DNEXUS_BUILD_DLL src/memory_tier.cpp src/model_loader.cpp src/detokenizer.cpp src/spec_attn.cpp src/louver.cpp src/unique_attn.cpp src/fast_mtp.cpp src/ssm_gdn.cpp src/paged_cache.cpp src/quantization.cpp src/moe_router.cpp src/transformer_engine.cpp src/forward_pass.cpp src/tensor_parallel.cpp src/qwen35_moe_engine.cpp src/nexus_engine.cpp src/nexus_abi.cpp src/nexus_backend.cpp -x c++ src/dak_offload.cu -o nexus_engine.dll -Wl,--out-implib,nexus_engine.lib
    if !ERRORLEVEL! neq 0 (
        echo [Build] Error compiling nexus_engine.dll
        exit /b !ERRORLEVEL!
    )
    copy /Y nexus_engine.dll python\nexus_llm\nexus_engine.dll >nul
    g++ -O3 -std=c++20 -D_USE_MATH_DEFINES -mavx2 -mfma -Iinclude src/main_bench.cpp nexus_engine.lib -o nexus_bench.exe
    if !ERRORLEVEL! neq 0 (
        echo [Build] Error compiling nexus_bench.exe
        exit /b !ERRORLEVEL!
    )
    echo [Build] Success! Created nexus_engine.dll and nexus_bench.exe
    goto :end
)

where cl >nul 2>nul
if %ERRORLEVEL%==0 (
    echo [Build] Compiling via MSVC cl...
    cl /O2 /std:c++20 /EHsc /D_USE_MATH_DEFINES /Iinclude /DNEXUS_BUILD_DLL /LD src\memory_tier.cpp src\model_loader.cpp src\detokenizer.cpp src\spec_attn.cpp src\louver.cpp src\unique_attn.cpp src\fast_mtp.cpp src\ssm_gdn.cpp src\paged_cache.cpp src\quantization.cpp src\moe_router.cpp src\transformer_engine.cpp src\forward_pass.cpp src\tensor_parallel.cpp src\qwen35_moe_engine.cpp src\nexus_engine.cpp src\nexus_abi.cpp src\nexus_backend.cpp /Tp src\dak_offload.cu /Fe:nexus_engine.dll
    if !ERRORLEVEL! neq 0 exit /b !ERRORLEVEL!
    copy /Y nexus_engine.dll python\nexus_llm\nexus_engine.dll >nul
    cl /O2 /std:c++20 /EHsc /D_USE_MATH_DEFINES /Iinclude src\main_bench.cpp nexus_engine.lib /Fe:nexus_bench.exe
    if !ERRORLEVEL! neq 0 exit /b !ERRORLEVEL!
    echo [Build] Success! Created nexus_engine.dll and nexus_bench.exe
    goto :end
)

echo [Build] Error: No C++ compiler found (zig, g++, or cl).
exit /b 1

:end
