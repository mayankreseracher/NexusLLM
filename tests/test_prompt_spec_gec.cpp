// Prompt-Based Speculative Decoding for GEC (arXiv:2612.01605, manifest id 75, Bucket 3):
// Proving test for the core mechanism in spec_attn.cpp.

#include "spec_attn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Prompt-Based Speculative Decoding for GEC (arXiv:2612.01605, id 75)..." << std::endl;

    PromptSpecGecConfig off;
    assert(prompt_spec_gec_select_source("GEC", 0.99f, off) == "NONE");
    PromptSpecGecConfig cfg; cfg.enabled = true;
    assert(prompt_spec_gec_select_source("GEC", 0.9f, cfg) == "PROMPT_EXEMPLAR");
    assert(prompt_spec_gec_select_source("GEC", 0.5f, cfg) == "BASE_DRAFT");
    assert(prompt_spec_gec_select_source("SUMMARY", 0.99f, cfg) == "BASE_DRAFT");

    std::cout << "[PASS] Prompt-Based Speculative Decoding for GEC (arXiv:2612.01605, id 75) passed!" << std::endl;
    return 0;
}
