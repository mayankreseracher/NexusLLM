#include "nexus_abi.h"
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int32_t> parse_csv_tokens(const std::string& csv) {
    std::vector<int32_t> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stoi(item));
        }
    }
    return out;
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string device_name;
    std::string json_out_path;
    std::string eval_tokens_csv;
    size_t num_requests = 16;
    size_t prompt_len = 128;
    size_t gen_len = 64;
    uint32_t tp_size = 1;
    bool run_eval_nll = false;
    bool json_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--device" && i + 1 < argc) {
            device_name = argv[++i];
        } else if (arg == "--requests" && i + 1 < argc) {
            num_requests = std::stoull(argv[++i]);
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt_len = std::stoull(argv[++i]);
        } else if (arg == "--gen" && i + 1 < argc) {
            gen_len = std::stoull(argv[++i]);
        } else if (arg == "--tp" && i + 1 < argc) {
            tp_size = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--eval-nll") {
            run_eval_nll = true;
        } else if (arg == "--eval-tokens" && i + 1 < argc) {
            eval_tokens_csv = argv[++i];
            run_eval_nll = true;
        } else if (arg == "--json") {
            json_mode = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                json_out_path = argv[++i];
            }
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--model <path|dir>] [--device <cpu|cuda|metal|rocm|sycl>]"
                      << " [--tp <N>] [--requests <N>] [--prompt <len>] [--gen <len>]"
                      << " [--eval-nll] [--eval-tokens <id1,id2,...>] [--json [out.json]]"
                      << std::endl;
            return 0;
        }
    }

    if (!json_mode) {
        std::cout << "================================================================" << std::endl;
        std::cout << "   NEXUS-LLM POST-TRAINING & TIERED INFERENCE BENCHMARK         " << std::endl;
        std::cout << "================================================================" << std::endl;
    }

    size_t tier0_bytes = 512ULL * 1024 * 1024;
    size_t tier1_bytes = 4ULL * 1024 * 1024 * 1024;
    size_t max_kv_blocks = 4096;

    NexusEngineHandle engine = nexus_create_engine(tier0_bytes, tier1_bytes, max_kv_blocks);
    if (!engine) {
        std::cerr << "Failed to initialize Nexus Engine!" << std::endl;
        return 1;
    }

    NexusPlatformInfo pinfo{};
    nexus_get_platform_info(&pinfo);

    if (!device_name.empty()) {
        nexus_set_compute_device(engine, device_name.c_str());
    }

    int32_t loaded_tensors = 0;
    if (!model_path.empty()) {
        int32_t status = nexus_load_model_auto(engine, model_path.c_str());
        if (status != 0) {
            std::cerr << "[Model Loading Error] Failed to load model (Code: " << status << ")" << std::endl;
            nexus_destroy_engine(engine);
            return 1;
        }
        loaded_tensors = nexus_get_loaded_tensor_count(engine);
    }

    if (tp_size > 1) {
        int32_t tp_rc = nexus_enable_tensor_parallel(engine, tp_size, "auto");
        if (tp_rc != 0) {
            std::cerr << "[TP Error] Failed to enable TP=" << tp_size << " (Code: " << tp_rc << ")" << std::endl;
            nexus_destroy_engine(engine);
            return 2;
        }
    }

    uint32_t vocab_size = nexus_get_vocab_size(engine);
    if (vocab_size == 0) vocab_size = 1000;

    if (!json_mode) {
        std::cout << "[Platform HW] OS=" << pinfo.os_name << " | Arch=" << pinfo.cpu_arch
                  << " | ISA=" << pinfo.vector_isa_name << std::endl;
        std::cout << "[Engine] Device=" << nexus_get_active_device_name(engine)
                  << " | Arch=" << nexus_get_model_architecture(engine)
                  << " | Vocab=" << vocab_size
                  << " | Tensors=" << loaded_tensors
                  << " | TP=" << tp_size << std::endl;
    }

    NexusEvalStats eval_stats{};
    bool has_eval = false;
    NexusGenTiming gen_timing{};
    bool has_single_gen = false;

    if (run_eval_nll) {
        std::vector<int32_t> eval_toks = parse_csv_tokens(eval_tokens_csv);
        if (eval_toks.size() < 2) {
            size_t len = (prompt_len >= 4) ? prompt_len : 32;
            eval_toks.resize(len);
            for (size_t i = 0; i < len; ++i) {
                eval_toks[i] = static_cast<int32_t>((i * 17 + 5) % vocab_size);
            }
        } else {
            for (auto& t : eval_toks) {
                t = ((t % static_cast<int32_t>(vocab_size)) + static_cast<int32_t>(vocab_size)) % static_cast<int32_t>(vocab_size);
            }
        }
        if (nexus_eval_sequence_nll(engine, eval_toks.data(), eval_toks.size(), &eval_stats, nullptr, 0) == 0) {
            has_eval = true;
        }

        size_t probe_prompt_len = std::min<size_t>(eval_toks.size(), 16);
        size_t probe_gen_len = std::min<size_t>(gen_len > 0 ? gen_len : 16, 64);
        std::vector<int32_t> out_seq(probe_gen_len, 0);
        if (nexus_generate_tokens(engine, eval_toks.data(), probe_prompt_len, probe_gen_len, 0.0f, -1, out_seq.data(), &gen_timing) > 0) {
            has_single_gen = true;
        }
    }

    const size_t PREFIX_LEN = prompt_len / 2;
    std::vector<int32_t> system_prefix(PREFIX_LEN);
    for (size_t i = 0; i < PREFIX_LEN; ++i) {
        system_prefix[i] = static_cast<int32_t>((100 + i) % vocab_size);
    }
    nexus_submit_request(engine, "req-prime-prefix", system_prefix.data(), PREFIX_LEN, 1);
    int32_t prime_out = 0;
    nexus_step_continuous_batch(engine, nullptr, &prime_out, 1);

    for (size_t r = 0; r < num_requests; ++r) {
        std::vector<int32_t> full_prompt = system_prefix;
        for (size_t i = PREFIX_LEN; i < prompt_len; ++i) {
            full_prompt.push_back(static_cast<int32_t>((300 + r * 13 + i) % vocab_size));
        }
        std::string req_id = "req-" + std::to_string(r);
        nexus_submit_request(engine, req_id.c_str(), full_prompt.data(), full_prompt.size(), gen_len);
    }

    auto t_start = std::chrono::high_resolution_clock::now();
    size_t total_tokens = 0;
    std::vector<int32_t> out_tokens(num_requests);
    for (size_t step = 0; step < gen_len + 10; ++step) {
        int32_t stepped = nexus_step_continuous_batch(engine, nullptr, out_tokens.data(), num_requests);
        total_tokens += static_cast<size_t>(stepped);
        if (stepped == 0 && step > 5) break;
    }
    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
    double tps = total_tokens / (elapsed_sec > 0.0 ? elapsed_sec : 1e-6);

    NexusLocalMemoryStats stats{};
    nexus_get_memory_stats(engine, &stats);
    NexusTPStats tp_stats{};
    nexus_get_tp_stats(engine, &tp_stats);

    std::ostringstream js;
    js << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"model\": \"" << model_path << "\",\n"
       << "  \"architecture\": \"" << nexus_get_model_architecture(engine) << "\",\n"
       << "  \"vocab_size\": " << vocab_size << ",\n"
       << "  \"loaded_tensors\": " << loaded_tensors << ",\n"
       << "  \"tp_size\": " << tp_stats.tp_size << ",\n"
       << "  \"collective_backend\": \"" << tp_stats.collective_backend << "\",\n"
       << "  \"weight_memory_reduction_ratio\": " << tp_stats.weight_memory_reduction_ratio << ",\n"
       << "  \"batch_output_tokens\": " << total_tokens << ",\n"
       << "  \"batch_elapsed_s\": " << elapsed_sec << ",\n"
       << "  \"batch_throughput_tps\": " << tps << ",\n"
       << "  \"prefix_cache_hit_rate\": " << stats.prefix_cache_hit_rate << ",\n"
       << "  \"has_eval\": " << (has_eval ? "true" : "false") << ",\n"
       << "  \"mean_nll\": " << eval_stats.mean_nll << ",\n"
       << "  \"perplexity\": " << eval_stats.perplexity << ",\n"
       << "  \"top1_accuracy_pct\": " << (eval_stats.num_scored_tokens ? (100.0 * eval_stats.top1_matches / eval_stats.num_scored_tokens) : 0.0) << ",\n"
       << "  \"top5_accuracy_pct\": " << (eval_stats.num_scored_tokens ? (100.0 * eval_stats.top5_matches / eval_stats.num_scored_tokens) : 0.0) << ",\n"
       << "  \"ttft_ms\": " << (has_single_gen ? gen_timing.ttft_ms : 0.0) << ",\n"
       << "  \"mean_tpot_ms\": " << (has_single_gen ? gen_timing.mean_tpot_ms : 0.0) << "\n"
       << "}\n";

    if (!json_out_path.empty()) {
        std::ofstream jf(json_out_path);
        jf << js.str();
    }

    if (json_mode) {
        std::cout << js.str();
    } else {
        std::cout << "\n======================== RESULTS ===============================" << std::endl;
        if (has_eval) {
            std::cout << " Eval Scored Tokens            : " << eval_stats.num_scored_tokens << std::endl;
            std::cout << " Mean NLL / Perplexity (PPL)   : " << std::fixed << std::setprecision(4)
                      << eval_stats.mean_nll << " / " << eval_stats.perplexity << std::endl;
            std::cout << " Top-1 / Top-5 Accuracy        : " << std::setprecision(2)
                      << (eval_stats.num_scored_tokens ? (100.0 * eval_stats.top1_matches / eval_stats.num_scored_tokens) : 0.0)
                      << "% / "
                      << (eval_stats.num_scored_tokens ? (100.0 * eval_stats.top5_matches / eval_stats.num_scored_tokens) : 0.0)
                      << "%" << std::endl;
        }
        if (has_single_gen) {
            std::cout << " Single-Stream TTFT / TPOT     : " << std::setprecision(3)
                      << gen_timing.ttft_ms << " ms / " << gen_timing.mean_tpot_ms << " ms" << std::endl;
        }
        std::cout << " Batch Output Tokens           : " << total_tokens << std::endl;
        std::cout << " Batch Throughput              : " << std::setprecision(2) << tps << " tokens/sec (TPS)" << std::endl;
        std::cout << " TP Reduction / Backend        : " << tp_stats.weight_memory_reduction_ratio << "x (" << tp_stats.collective_backend << ")" << std::endl;
        std::cout << " Host RAM Inactive Weights     : " << (stats.tier1_inactive_bytes / (1024 * 1024)) << " MB" << std::endl;
        std::cout << " Radix Prefix Cache Hit Rate   : " << std::setprecision(1) << (stats.prefix_cache_hit_rate * 100.0) << " %" << std::endl;
        std::cout << "================================================================" << std::endl;
    }

    nexus_destroy_engine(engine);
    return 0;
}
