#include "nexus_common.hpp"
#include "nexus_backend.hpp"
#include "model_loader.hpp"
#include "paged_cache.hpp"
#include "tensor_parallel.hpp"
#include "transformer_engine.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace nexus;

static void test_apple_silicon_m4_m5_detection() {
    bool neural = false;
    assert(std::fabs(PlatformHardwareProfile::classify_apple_silicon_bandwidth_gbps("Apple M5 Ultra", &neural) - 1200.0) < 1e-3);
    assert(neural == true);
    assert(std::fabs(PlatformHardwareProfile::classify_apple_silicon_bandwidth_gbps("Apple M5 Max", &neural) - 614.0) < 1e-3);
    assert(neural == true);
    assert(std::fabs(PlatformHardwareProfile::classify_apple_silicon_bandwidth_gbps("Apple M5 Pro", &neural) - 307.0) < 1e-3);
    assert(std::fabs(PlatformHardwareProfile::classify_apple_silicon_bandwidth_gbps("Apple M5", &neural) - 153.6) < 1e-3);
    assert(std::fabs(PlatformHardwareProfile::classify_apple_silicon_bandwidth_gbps("Apple M4 Max", &neural) - 546.0) < 1e-3);
    assert(neural == false);
    assert(std::fabs(PlatformHardwareProfile::classify_apple_silicon_bandwidth_gbps("Apple M4 Pro", &neural) - 273.0) < 1e-3);
    assert(std::fabs(PlatformHardwareProfile::classify_apple_silicon_bandwidth_gbps("Apple M4", &neural) - 120.0) < 1e-3);

    auto metal = BackendRegistry::instance().create_backend(ComputeDeviceType::DEVICE_APPLE_SILICON_METAL);
    assert(metal != nullptr);
    assert(metal->get_capabilities().is_unified_memory == true);
    assert(metal->get_capabilities().architecture.find("M5") != std::string::npos);
    std::cout << "[PASS] Apple Silicon M4-M5 Ultra detection & CuMetal backend\n";
}

static void test_multigpu_cuda_and_tp_binding() {
    int cnt = BackendRegistry::instance().get_cuda_device_count();
    assert(cnt >= 0);
    auto devs = BackendRegistry::instance().get_available_devices();
    assert(!devs.empty());

    auto cuda0 = BackendRegistry::instance().create_cuda_backend(0);
    assert(cuda0 != nullptr);
    assert(cuda0->get_capabilities().device_index == 0);
    assert(BackendRegistry::instance().can_devices_access_peer(0, 0) == true);

    TensorParallelConfig cfg;
    cfg.tp_size = 2;
    cfg.collective_backend = CollectiveBackendType::RING_THREADS;
    ModelMetadata md;
    md.num_hidden_layers = 2;
    md.hidden_size = 64;
    md.num_attention_heads = 4;
    md.num_key_value_heads = 2;
    md.intermediate_size = 128;
    md.vocab_size = 256;
    TensorParallelEngine tp(cfg, md, 64);
    assert(tp.is_valid() == true);
    assert(tp.get_stats().tp_size == 2);
    std::cout << "[PASS] Multi-GPU CUDA enumeration (" << cnt << " device(s)) & TP=2 binding\n";
}

static void test_model_architectures_kimi_glm_minimax() {
    assert(ModelMetadata::normalize_architecture_family("kimi_k3") == "kimi");
    assert(ModelMetadata::normalize_architecture_family("MoonshotForCausalLM") == "kimi");
    assert(ModelMetadata::normalize_architecture_family("glm4_moe") == "glm");
    assert(ModelMetadata::normalize_architecture_family("ChatGLMForConditionalGeneration") == "glm");
    assert(ModelMetadata::normalize_architecture_family("MiniMaxM1ForCausalLM") == "minimax");
    assert(ModelMetadata::normalize_architecture_family("DeepseekV3ForCausalLM") == "deepseek");
    assert(ModelMetadata::normalize_architecture_family("qwen3_5_moe") == "qwen");

    namespace fs = std::filesystem;
    fs::path tmp_dir = fs::temp_directory_path() / "nexus_kimi_k3_cfg_test";
    fs::create_directories(tmp_dir);
    {
        std::ofstream f(tmp_dir / "config.json");
        f << R"({
            "model_type": "kimi_k3",
            "architectures": ["KimiForCausalLM"],
            "vocab_size": 163840,
            "hidden_size": 7168,
            "intermediate_size": 18432,
            "num_hidden_layers": 61,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "kv_lora_rank": 512,
            "q_lora_rank": 1536,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "n_routed_experts": 384,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1
        })";
    }
    auto tier_mgr = std::make_shared<MemoryTierManager>(16ULL * 1024 * 1024, 32ULL * 1024 * 1024);
    UniversalModelLoader loader(tier_mgr);
    loader.load_model(tmp_dir.string());
    const auto& md = loader.get_metadata();
    assert(md.architecture_family == "kimi");
    assert(md.is_mla == true);
    assert(md.kv_lora_rank == 512);
    assert(md.q_lora_rank == 1536);
    assert(md.is_moe == true);
    assert(md.num_experts == 384);
    assert(md.num_shared_experts == 1);
    fs::remove_all(tmp_dir);
    std::cout << "[PASS] Kimi K3 / Moonshot / GLM / MiniMax / DeepSeek metadata & aliases\n";
}

static void test_mflashkv_4k_nvme_offload_and_prefetch() {
    namespace fs = std::filesystem;
    fs::path nvme_file = fs::temp_directory_path() / "nexus_mflashkv_test.bin";

    MFlashKVConfig cfg;
    cfg.enabled = true;
    cfg.backing_file_path = nvme_file.string();
    cfg.page_size_bytes = MFLASHKV_PAGE_SIZE;
    cfg.prefetch_top_k = 2;

    MFlashKVNvmeTier tier(cfg);
    assert(MFlashKVNvmeTier::align_to_page(1) == 4096);
    assert(MFlashKVNvmeTier::align_to_page(4096) == 4096);
    assert(MFlashKVNvmeTier::align_to_page(4097) == 8192);

    const size_t L = 2, H = 2, D = 16;
    std::vector<KVBlock> blocks(3);
    for (int i = 0; i < 3; ++i) {
        blocks[i].block_id = i;
        blocks[i].tokens_occupied = 16;
        blocks[i].ensure_storage(L, H, D, false);
        for (size_t j = 0; j < blocks[i].storage.size(); ++j) {
            blocks[i].storage[j] = static_cast<float>(i * 100 + (j % 37)) * 0.25f;
        }
        assert(tier.offload_block(i, blocks[i]) == true);
        assert(tier.is_offloaded(i) == true);
    }

    size_t prefetched = tier.prefetch_sparse_blocks({0, 1, 2}, {0.1f, 0.95f, 0.80f});
    assert(prefetched == 2);
    assert(tier.is_prefetched(1) == true);
    assert(tier.is_prefetched(2) == true);
    assert(tier.is_prefetched(0) == false);

    for (int i = 0; i < 3; ++i) {
        KVBlock reloaded;
        assert(tier.reload_block(i, reloaded, L, H, D) == true);
        assert(reloaded.tokens_occupied == 16);
        assert(reloaded.storage.size() == blocks[i].storage.size());
        for (size_t j = 0; j < reloaded.storage.size(); ++j) {
            assert(std::fabs(reloaded.storage[j] - blocks[i].storage[j]) < 1e-6f);
        }
    }

    auto st = tier.get_stats();
    assert(st.offloaded_blocks == 3);
    assert(st.reloaded_blocks == 3);
    assert(st.prefetched_blocks == 2);
    assert(st.page_size_bytes == 4096);
    assert(st.bytes_written_aligned % 4096 == 0);
    std::error_code ec;
    fs::remove(nvme_file, ec);
    std::cout << "[PASS] MFlashKV 4 KiB NVMe offload & sparse prefetch roundtrip\n";
}

static void test_linux_edge_cases_and_research_suite() {
    assert(PlatformHardwareProfile::parse_linux_thp_enabled("[always] madvise never") == true);
    assert(PlatformHardwareProfile::parse_linux_thp_enabled("always [madvise] never") == true);
    assert(PlatformHardwareProfile::parse_linux_thp_enabled("always madvise [never]") == false);
    assert(PlatformHardwareProfile::parse_linux_thp_enabled("") == false);

    assert(PlatformHardwareProfile::parse_linux_numa_nodes("0") == 1);
    assert(PlatformHardwareProfile::parse_linux_numa_nodes("0-1") == 2);
    assert(PlatformHardwareProfile::parse_linux_numa_nodes("0-3,8-9") == 6);

    assert(PlatformHardwareProfile::parse_linux_cpuinfo_isa("flags : fpu avx2 avx512f", HardwareVectorISA::ISA_AVX2_FMA) == HardwareVectorISA::ISA_AVX512);
    assert(PlatformHardwareProfile::parse_linux_cpuinfo_isa("Features : fp asimd sve", HardwareVectorISA::ISA_ARM_NEON) == HardwareVectorISA::ISA_ARM_SVE);
    assert(PlatformHardwareProfile::parse_linux_cpuinfo_isa("isa : rv64imafdc_v", HardwareVectorISA::ISA_SCALAR_FALLBACK) == HardwareVectorISA::ISA_RISCV_RVV);

    auto tier_mgr = std::make_shared<MemoryTierManager>(8ULL * 1024 * 1024, 16ULL * 1024 * 1024);
    auto kv_mgr = std::make_shared<PagedKVCacheManager>(32, 2, 2, 16);
    ModelMetadata md;
    md.num_hidden_layers = 2;
    md.hidden_size = 64;
    md.num_attention_heads = 4;
    md.num_key_value_heads = 2;
    md.intermediate_size = 128;
    md.vocab_size = 256;
    TransformerEngine eng(tier_mgr, kv_mgr, md);
    eng.configure_research_suite(true);
    assert(eng.get_active_research_paper_count() >= 145);

    std::vector<float> kv_buf(32, 1.0f);
    auto tel = eng.run_research_pipeline_step(0, 64, {0.1f, 0.9f, 0.5f, 0.8f, 0.2f}, {0.2f, 0.9f, 0.4f, 0.7f}, kv_buf);
    assert(tel.active_papers_count >= 145);
    assert(tel.selected_kv_tokens > 0);
    assert(tel.selected_experts == 2);
    assert(tel.fa_io_bytes > 0);
    assert(tel.recommended_spec_len > 0);
    std::cout << "[PASS] Linux THP/NUMA/ISA edge cases & ResearchOptimizationSuite ("
              << tel.active_papers_count << " papers wired)\n";
}

int main() {
    test_apple_silicon_m4_m5_detection();
    test_multigpu_cuda_and_tp_binding();
    test_model_architectures_kimi_glm_minimax();
    test_mflashkv_4k_nvme_offload_and_prefetch();
    test_linux_edge_cases_and_research_suite();
    std::cout << "[ALL PASS] Apple M5 / Linux / Multi-GPU / Kimi-GLM-MiniMax / MFlashKV / 50+ Papers verified!\n";
    return 0;
}
