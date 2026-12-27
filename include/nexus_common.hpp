#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <functional>
#include <cstring>
#include <cstdlib>
#include <new>
#include <iostream>
#include <fstream>
#include <sstream>
#include <thread>
#include <limits>
#if defined(__APPLE__) && defined(__MACH__)
    #include <sys/sysctl.h>
#endif

// ============================================================================
// OS & Platform Identification
// ============================================================================
#if defined(_WIN32) || defined(_WIN64)
    #define NEXUS_PLATFORM_WINDOWS 1
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#elif defined(__APPLE__) && defined(__MACH__)
    #define NEXUS_PLATFORM_MACOS 1
    #define NEXUS_PLATFORM_POSIX 1
    #include <sys/mman.h>
    #include <sys/types.h>
    #include <sys/sysctl.h>
    #include <unistd.h>
    #include <mach/mach.h>
#elif defined(__linux__)
    #define NEXUS_PLATFORM_LINUX 1
    #define NEXUS_PLATFORM_POSIX 1
    #include <sys/mman.h>
    #include <sys/types.h>
    #include <unistd.h>
    #include <sched.h>
#else
    #define NEXUS_PLATFORM_POSIX 1
    #include <sys/mman.h>
    #include <unistd.h>
#endif

// ============================================================================
// CPU Architecture & Vector Engine Identification
// ============================================================================
#if defined(__aarch64__) || defined(_M_ARM64)
    #define NEXUS_ARCH_AARCH64 1
    #if defined(__ARM_NEON) || defined(__APPLE__) || defined(__linux__)
        #define NEXUS_HAVE_ARM_NEON 1
        #include <arm_neon.h>
    #endif
#elif defined(__x86_64__) || defined(_M_X64)
    #define NEXUS_ARCH_X86_64 1
    #if (defined(__AVX2__) && defined(__FMA__)) || defined(_MSC_VER)
        #if !defined(NEXUS_NO_AVX2)
            #define NEXUS_HAVE_AVX2 1
            #include <immintrin.h>
        #endif
    #endif
#elif defined(__riscv) && (__riscv_xlen == 64)
    #define NEXUS_ARCH_RISCV64 1
#elif defined(__powerpc64__) || defined(__ppc64__)
    #define NEXUS_ARCH_PPC64 1
#elif defined(__loongarch64)
    #define NEXUS_ARCH_LOONGARCH64 1
#else
    #define NEXUS_ARCH_GENERIC 1
#endif

// Cache line and SIMD alignment
constexpr size_t NEXUS_ALIGNMENT = 64; 

inline void* nexus_aligned_alloc(size_t alignment, size_t size) {
    size_t sz = (size + alignment - 1) & ~(alignment - 1);
#if defined(NEXUS_PLATFORM_WINDOWS)
    return VirtualAlloc(NULL, sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#elif defined(NEXUS_PLATFORM_POSIX)
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, sz) == 0) {
        return ptr;
    }
    return nullptr;
#else
    return std::malloc(sz);
#endif
}

inline void nexus_aligned_free(void* ptr) {
    if (!ptr) return;
#if defined(NEXUS_PLATFORM_WINDOWS)
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    std::free(ptr);
#endif
} 

namespace nexus {

enum class OperatingSystem : uint32_t {
    OS_WINDOWS = 0,
    OS_MACOS_DARWIN = 1,
    OS_LINUX_UBUNTU_DEBIAN = 2,
    OS_LINUX_RHEL_CENTOS_ROCKY = 3,
    OS_LINUX_FEDORA = 4,
    OS_LINUX_ARCH = 5,
    OS_LINUX_ALPINE = 6,
    OS_LINUX_GENERIC = 7,
    OS_OTHER_POSIX = 8
};

enum class HardwareVectorISA : uint32_t {
    ISA_SCALAR_FALLBACK = 0,
    ISA_ARM_NEON = 1,
    ISA_AVX2_FMA = 2,
    ISA_AVX512 = 3,
    ISA_ARM_SVE = 4,
    ISA_RISCV_RVV = 5,
    ISA_PPC_VSX = 6,
    ISA_LOONGARCH_LASX = 7
};

struct PlatformHardwareProfile {
    OperatingSystem os = OperatingSystem::OS_OTHER_POSIX;
    std::string os_name = "Unknown POSIX";
    std::string cpu_arch = "generic";
    HardwareVectorISA vector_isa = HardwareVectorISA::ISA_SCALAR_FALLBACK;
    std::string vector_isa_name = "Scalar";
    
    bool is_unified_memory = false;          // True on Apple Silicon (M1-M5 Ultra) & APUs
    bool has_transparent_hugepages = false;  // Linux THP (2MB/1GB pages)
    bool has_posix_madvise = false;          // madvise support (WILLNEED, DONTNEED, HUGEPAGE)
    bool has_memory_pinning = false;         // mlock / VirtualLock
    uint32_t numa_nodes_count = 1;
    uint32_t hardware_concurrency = 1;
    size_t cgroup_memory_limit_bytes = 0;     // Linux container cgroup v1/v2 limit (0 = unlimited)
    double theoretical_bandwidth_gbps = 0.0;
    std::string apple_chip_generation;       // e.g., "M5 Ultra", "M4 Max", etc.
    bool has_gpu_neural_accelerators = false;// Apple M5+ GPU Neural Accelerators / Tensor Cores
    std::string performance_tier_description;

    // Parse /sys/kernel/mm/transparent_hugepage/enabled content:
    // returns true unless "[never]" is the active mode or content is empty.
    static bool parse_linux_thp_enabled(const std::string& content) {
        if (content.empty()) return false;
        if (content.find("[never]") != std::string::npos) return false;
        return (content.find("[always]") != std::string::npos ||
                content.find("[madvise]") != std::string::npos ||
                content.find("always") != std::string::npos);
    }

    // Parse /sys/devices/system/node/online (e.g. "0", "0-1", "0-3,8-9") into node count.
    static uint32_t parse_linux_numa_nodes(const std::string& online_spec) {
        if (online_spec.empty()) return 1;
        uint32_t count = 0;
        std::stringstream ss(online_spec);
        std::string token;
        while (std::getline(ss, token, ',')) {
            size_t dash = token.find('-');
            try {
                if (dash != std::string::npos) {
                    int a = std::stoi(token.substr(0, dash));
                    int b = std::stoi(token.substr(dash + 1));
                    if (b >= a) count += static_cast<uint32_t>(b - a + 1);
                } else {
                    (void)std::stoi(token);
                    count += 1;
                }
            } catch (...) {}
        }
        return count > 0 ? count : 1;
    }

    // Parse Linux /proc/cpuinfo flags/isa line to refine vector ISA (AVX-512, SVE, RVV).
    static HardwareVectorISA parse_linux_cpuinfo_isa(const std::string& cpuinfo_text, HardwareVectorISA base_isa) {
        if (cpuinfo_text.find("avx512f") != std::string::npos) return HardwareVectorISA::ISA_AVX512;
        if (cpuinfo_text.find("sve") != std::string::npos && base_isa == HardwareVectorISA::ISA_ARM_NEON) {
            return HardwareVectorISA::ISA_ARM_SVE;
        }
        if (cpuinfo_text.find("rv64") != std::string::npos && cpuinfo_text.find("_v") != std::string::npos) {
            return HardwareVectorISA::ISA_RISCV_RVV;
        }
        return base_isa;
    }

    // Classify Apple Silicon UMA peak bandwidth (GB/s) from chip brand string (M1 through M5 Ultra).
    static double classify_apple_silicon_bandwidth_gbps(const std::string& chip_name, bool* out_neural_accel = nullptr) {
        if (out_neural_accel) *out_neural_accel = false;
        auto has = [&](const char* sub) {
            return chip_name.find(sub) != std::string::npos;
        };
        if (has("M5")) {
            if (out_neural_accel) *out_neural_accel = true; // M5 Fusion Architecture + GPU Neural Accelerators
            if (has("Ultra")) return 1200.0;
            if (has("Max"))   return 614.0;
            if (has("Pro"))   return 307.0;
            return 153.6;
        }
        if (has("M4")) {
            if (has("Ultra")) return 820.0;
            if (has("Max"))   return 546.0;
            if (has("Pro"))   return 273.0;
            return 120.0;
        }
        if (has("M3")) {
            if (has("Ultra")) return 800.0;
            if (has("Max"))   return 400.0;
            if (has("Pro"))   return 150.0;
            return 100.0;
        }
        if (has("M2")) {
            if (has("Ultra")) return 800.0;
            if (has("Max"))   return 400.0;
            if (has("Pro"))   return 200.0;
            return 100.0;
        }
        if (has("M1")) {
            if (has("Ultra")) return 800.0;
            if (has("Max"))   return 400.0;
            if (has("Pro"))   return 200.0;
            return 68.25;
        }
        return 410.0;
    }

    static PlatformHardwareProfile detect() {
        PlatformHardwareProfile profile;
        profile.hardware_concurrency = std::thread::hardware_concurrency();
        if (profile.hardware_concurrency == 0) profile.hardware_concurrency = 1;

#if defined(NEXUS_PLATFORM_WINDOWS)
        profile.os = OperatingSystem::OS_WINDOWS;
        profile.os_name = "Microsoft Windows (NT Kernel)";
        profile.has_memory_pinning = true;
        profile.has_posix_madvise = false;
        profile.has_transparent_hugepages = false;
        profile.is_unified_memory = false;
        profile.theoretical_bandwidth_gbps = 64.0; // Typical Dual/Quad Channel DDR5
        profile.performance_tier_description = "Windows Tiered Host-VRAM Pipeline via VirtualAlloc & PCIe DMA";
#elif defined(NEXUS_PLATFORM_MACOS)
        profile.os = OperatingSystem::OS_MACOS_DARWIN;
        profile.os_name = "Apple macOS Darwin";
        profile.has_posix_madvise = true;
        profile.has_memory_pinning = true;

#if defined(NEXUS_ARCH_AARCH64)
        profile.is_unified_memory = true; // Apple Silicon Unified Memory Architecture
        profile.cpu_arch = "ARM64 (Apple Silicon M1-M5 Ultra)";
        profile.vector_isa = HardwareVectorISA::ISA_ARM_NEON;
        profile.vector_isa_name = "ARM NEON 128-bit + Apple AMX / M5 Neural Accelerators";
        std::string chip_brand = "Apple Silicon";
        char brand_buf[256] = {0};
        size_t brand_len = sizeof(brand_buf);
        if (sysctlbyname("machdep.cpu.brand_string", brand_buf, &brand_len, nullptr, 0) == 0 && brand_buf[0] != '\0') {
            chip_brand = brand_buf;
        }
        profile.apple_chip_generation = chip_brand;
        profile.theoretical_bandwidth_gbps = classify_apple_silicon_bandwidth_gbps(chip_brand, &profile.has_gpu_neural_accelerators);
        profile.performance_tier_description = "Apple Silicon Zero-Copy UMA Tier (" + chip_brand + ", 0 PCIe latency)";
#else
        profile.is_unified_memory = false;
        profile.cpu_arch = "x86_64 (Intel Mac)";
        profile.vector_isa = HardwareVectorISA::ISA_AVX2_FMA;
        profile.vector_isa_name = "AVX2 + FMA";
        profile.theoretical_bandwidth_gbps = 50.0;
        profile.performance_tier_description = "macOS Intel POSIX mmap Tier";
#endif

#elif defined(NEXUS_PLATFORM_LINUX)
        profile.os = OperatingSystem::OS_LINUX_GENERIC;
        profile.os_name = "Linux Generic (GNU/Linux)";
        profile.has_posix_madvise = true;
        profile.has_memory_pinning = true;

        // Distro identification via /etc/os-release
        std::ifstream os_release("/etc/os-release");
        if (os_release.is_open()) {
            std::string line;
            while (std::getline(os_release, line)) {
                if (line.rfind("ID=", 0) == 0) {
                    std::string id = line.substr(3);
                    if (id.size() >= 2 && id.front() == '"' && id.back() == '"') {
                        id = id.substr(1, id.size() - 2);
                    }
                    if (id == "ubuntu" || id == "debian") {
                        profile.os = OperatingSystem::OS_LINUX_UBUNTU_DEBIAN;
                        profile.os_name = (id == "ubuntu") ? "Ubuntu Linux" : "Debian GNU/Linux";
                    } else if (id == "rhel" || id == "centos" || id == "rocky" || id == "almalinux") {
                        profile.os = OperatingSystem::OS_LINUX_RHEL_CENTOS_ROCKY;
                        profile.os_name = "RHEL/Rocky/CentOS Enterprise Linux";
                    } else if (id == "fedora") {
                        profile.os = OperatingSystem::OS_LINUX_FEDORA;
                        profile.os_name = "Fedora Linux";
                    } else if (id == "arch" || id == "manjaro") {
                        profile.os = OperatingSystem::OS_LINUX_ARCH;
                        profile.os_name = "Arch Linux";
                    } else if (id == "alpine") {
                        profile.os = OperatingSystem::OS_LINUX_ALPINE;
                        profile.os_name = "Alpine Linux (musl libc)";
                    }
                }
            }
        }

        // Check Transparent Huge Pages (THP) support (guard against "[never]")
        std::ifstream thp_file("/sys/kernel/mm/transparent_hugepage/enabled");
        if (thp_file.is_open()) {
            std::string thp_line;
            std::getline(thp_file, thp_line);
            profile.has_transparent_hugepages = parse_linux_thp_enabled(thp_line);
        }

        // Detect NUMA node count from sysfs
        std::ifstream numa_file("/sys/devices/system/node/online");
        if (numa_file.is_open()) {
            std::string numa_line;
            std::getline(numa_file, numa_line);
            profile.numa_nodes_count = parse_linux_numa_nodes(numa_line);
        }

        // Detect Linux container cgroup v2/v1 memory limit
        {
            std::ifstream cg2("/sys/fs/cgroup/memory.max");
            std::string val;
            if (cg2.is_open() && std::getline(cg2, val) && val != "max") {
                try { profile.cgroup_memory_limit_bytes = std::stoull(val); } catch (...) {}
            } else {
                std::ifstream cg1("/sys/fs/cgroup/memory/memory.limit_in_bytes");
                if (cg1.is_open() && std::getline(cg1, val)) {
                    try {
                        unsigned long long lim = std::stoull(val);
                        if (lim < (1ULL << 60)) profile.cgroup_memory_limit_bytes = lim;
                    } catch (...) {}
                }
            }
        }

        profile.is_unified_memory = false;
        profile.theoretical_bandwidth_gbps = (profile.numa_nodes_count > 1) ? 170.0 : 85.0; // Multi-socket DDR5 / PCIe Gen5
        profile.performance_tier_description = profile.has_transparent_hugepages
            ? "Linux Transparent Huge Pages (THP 2MB) + madvise(WILLNEED) Tier"
            : "Linux Standard 4KB Page + madvise(WILLNEED) Tier (THP disabled)";
#else
        profile.os = OperatingSystem::OS_OTHER_POSIX;
        profile.os_name = "Generic POSIX";
        profile.has_posix_madvise = true;
        profile.is_unified_memory = false;
        profile.theoretical_bandwidth_gbps = 32.0;
        profile.performance_tier_description = "Standard POSIX mmap Fallback Tier";
#endif

#if defined(NEXUS_ARCH_AARCH64) && !defined(NEXUS_PLATFORM_MACOS)
        profile.cpu_arch = "ARM64 (aarch64)";
        profile.vector_isa = HardwareVectorISA::ISA_ARM_NEON;
        profile.vector_isa_name = "ARM NEON";
#elif defined(NEXUS_ARCH_X86_64) && !defined(NEXUS_PLATFORM_MACOS)
        profile.cpu_arch = "x86_64";
        profile.vector_isa = HardwareVectorISA::ISA_AVX2_FMA;
        profile.vector_isa_name = "AVX2 + FMA";
#elif defined(NEXUS_ARCH_RISCV64)
        profile.cpu_arch = "RISC-V 64 (riscv64)";
        profile.vector_isa = HardwareVectorISA::ISA_RISCV_RVV;
        profile.vector_isa_name = "RISC-V Vector (RVV)";
#elif defined(NEXUS_ARCH_PPC64)
        profile.cpu_arch = "PowerPC64 LE (ppc64le)";
        profile.vector_isa = HardwareVectorISA::ISA_PPC_VSX;
        profile.vector_isa_name = "POWER VSX";
#elif defined(NEXUS_ARCH_LOONGARCH64)
        profile.cpu_arch = "LoongArch64 (loongarch64)";
        profile.vector_isa = HardwareVectorISA::ISA_LOONGARCH_LASX;
        profile.vector_isa_name = "LoongArch LASX";
#elif !defined(NEXUS_ARCH_AARCH64) && !defined(NEXUS_ARCH_X86_64)
        profile.cpu_arch = "Unknown ISA";
        profile.vector_isa = HardwareVectorISA::ISA_SCALAR_FALLBACK;
        profile.vector_isa_name = "Scalar Fallback";
#endif
#if defined(NEXUS_PLATFORM_LINUX)
        {
            std::ifstream cpuinfo("/proc/cpuinfo");
            if (cpuinfo.is_open()) {
                std::string all_cpuinfo((std::istreambuf_iterator<char>(cpuinfo)), std::istreambuf_iterator<char>());
                auto refined = parse_linux_cpuinfo_isa(all_cpuinfo, profile.vector_isa);
                if (refined != profile.vector_isa) {
                    profile.vector_isa = refined;
                    if (refined == HardwareVectorISA::ISA_AVX512) profile.vector_isa_name = "AVX-512F + FMA";
                    else if (refined == HardwareVectorISA::ISA_ARM_SVE) profile.vector_isa_name = "ARM SVE + NEON";
                }
                if (all_cpuinfo.find("GH200") != std::string::npos || all_cpuinfo.find("Grace") != std::string::npos) {
                    profile.is_unified_memory = true; // NVLink-C2C coherent memory
                }
            }
        }
#endif
        return profile;
    }
};

enum class DataType : uint32_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
    FP8_E4M3 = 3,
    INT8 = 4,
    INT4_AWQ = 5,
    INT4_GPTQ = 6,
    GGUF_Q4_0 = 7,
    GGUF_Q4_K = 8,
    GGUF_Q8_0 = 9,
    GGUF_Q5_0 = 10,
    GGUF_Q5_K = 11,
    GGUF_Q6_K = 12,
    GGUF_Q2_K = 13,
    GGUF_Q3_K = 14,
    MXFP4 = 15,
    UNKNOWN = 16
};

inline size_t get_element_size_bits(DataType dt) {
    switch (dt) {
        case DataType::FP32: return 32;
        case DataType::FP16: return 16;
        case DataType::BF16: return 16;
        case DataType::FP8_E4M3: return 8;
        case DataType::INT8: return 8;
        case DataType::INT4_AWQ: return 4;
        case DataType::INT4_GPTQ: return 4;
        case DataType::GGUF_Q2_K: return 3;
        case DataType::GGUF_Q3_K: return 4;
        case DataType::GGUF_Q4_0: return 5;
        case DataType::GGUF_Q4_K: return 5;
        case DataType::GGUF_Q5_0: return 6;
        case DataType::GGUF_Q5_K: return 6;
        case DataType::GGUF_Q6_K: return 7;
        case DataType::GGUF_Q8_0: return 9;
        case DataType::MXFP4:
            // LIMITATION: MXFP4 has a fractional bit width of 4.25 bits/element (17 bytes per 32 elements).
            // This integer-returning API cannot represent fractional bit widths without silent truncation/rounding error.
            // Sizing MUST use TensorShape::total_bytes() with block-based arithmetic: (num_elements / 32) * 17.
            // Return 0 to prevent callers from silently calculating incorrect sizes (e.g. using 4 or 5 bits).
            return 0;
        default: return 32;
    }
}

enum class MemoryTier : uint32_t {
    TIER0_ACTIVE_WORKING_SET = 0, // Fast Accelerator / Pinned L1 cache
    TIER1_HOST_SYSTEM_RAM   = 1, // Paged Host RAM (for inactive weights/layers/experts)
    TIER2_NVME_FLASH        = 2  // Flash / Memory-mapped SSD backing
};

enum class ModelFormat : uint32_t {
    SAFETENSORS = 0,
    GGUF        = 1,
    PYTORCH_BIN = 2,
    ONNX        = 3,
    RAW_BINARY  = 4
};

struct TensorShape {
    std::vector<size_t> dims;

    size_t num_elements() const {
        if (dims.empty()) return 0;
        size_t count = 1;
        for (auto d : dims) count *= d;
        return count;
    }

    size_t total_bytes(DataType dt) const {
        if (dt == DataType::MXFP4) {
            // Block-based arithmetic: 32 elements pack into 17 bytes (1B E8M0 scale + 16B E2M1 payload)
            // Includes divisibility and overflow checks per Stage A acceptance requirements.
            size_t elements = num_elements();
            if (elements == 0 || elements % 32 != 0) {
                return 0; // Invalid for block-quantized MXFP4 (must be positive multiple of 32)
            }
            size_t blocks = elements / 32;
            if (blocks > (std::numeric_limits<size_t>::max() / 17)) {
                return 0; // Overflow guard
            }
            return blocks * 17;
        }
        size_t elements = num_elements();
        if (dt == DataType::GGUF_Q4_0 && elements > 0 && (elements % 32) == 0) {
            return (elements / 32) * 18;
        }
        if (dt == DataType::GGUF_Q8_0 && elements > 0 && (elements % 32) == 0) {
            return (elements / 32) * 34;
        }
        if (dt == DataType::GGUF_Q5_K && elements > 0 && (elements % 256) == 0) {
            return (elements / 256) * 176;
        }
        if (dt == DataType::GGUF_Q6_K && elements > 0 && (elements % 256) == 0) {
            return (elements / 256) * 210;
        }
        size_t bits = elements * get_element_size_bits(dt);
        return (bits + 7) / 8;
    }
};

struct TensorView {
    std::string name;
    DataType dtype;
    TensorShape shape;
    void* host_ptr = nullptr;
    void* active_ptr = nullptr;
    MemoryTier current_tier = MemoryTier::TIER1_HOST_SYSTEM_RAM;
    size_t byte_size = 0;
    bool is_active = false;
    std::atomic<uint32_t> access_count{0};
    uint64_t last_accessed_step = 0;
};

// Error codes addressing root causes from arXiv:2506.09713
constexpr int32_t NEXUS_ERR_MISSING_TENSOR = -4;

enum class NexusStatus : int32_t {
    SUCCESS = 0,
    ERROR_OUT_OF_HOST_MEMORY = -1,
    ERROR_OUT_OF_TIER0_MEMORY = -2,
    ERROR_FORMAT_UNSUPPORTED = -3,
    ERROR_TENSOR_NOT_FOUND = -4,
    ERROR_SHAPE_MISMATCH = -5,
    ERROR_INVALID_KV_BLOCK = -6,
    ERROR_NUMERICAL_OVERFLOW = -7,
    ERROR_ASYNC_PREFETCH_FAILED = -8,
    ERROR_INVALID_ARGUMENT = -9
};

inline const char* status_to_string(NexusStatus status) {
    switch (status) {
        case NexusStatus::SUCCESS: return "SUCCESS";
        case NexusStatus::ERROR_OUT_OF_HOST_MEMORY: return "ERROR_OUT_OF_HOST_MEMORY";
        case NexusStatus::ERROR_OUT_OF_TIER0_MEMORY: return "ERROR_OUT_OF_TIER0_MEMORY";
        case NexusStatus::ERROR_FORMAT_UNSUPPORTED: return "ERROR_FORMAT_UNSUPPORTED";
        case NexusStatus::ERROR_TENSOR_NOT_FOUND: return "ERROR_TENSOR_NOT_FOUND";
        case NexusStatus::ERROR_SHAPE_MISMATCH: return "ERROR_SHAPE_MISMATCH";
        case NexusStatus::ERROR_INVALID_KV_BLOCK: return "ERROR_INVALID_KV_BLOCK";
        case NexusStatus::ERROR_NUMERICAL_OVERFLOW: return "ERROR_NUMERICAL_OVERFLOW";
        case NexusStatus::ERROR_ASYNC_PREFETCH_FAILED: return "ERROR_ASYNC_PREFETCH_FAILED";
        case NexusStatus::ERROR_INVALID_ARGUMENT: return "ERROR_INVALID_ARGUMENT";
        default: return "UNKNOWN_ERROR";
    }
}

// Microsecond local latency timer
class ScopedTimer {
public:
    ScopedTimer(double* out_duration_us) : out_duration_(out_duration_us), start_(std::chrono::high_resolution_clock::now()) {}
    ~ScopedTimer() {
        if (out_duration_) {
            auto end = std::chrono::high_resolution_clock::now();
            *out_duration_ = std::chrono::duration<double, std::micro>(end - start_).count();
        }
    }
private:
    double* out_duration_;
    std::chrono::time_point<std::chrono::high_resolution_clock> start_;
};

} // namespace nexus
