// ASR MoE Dynamic Downsampling (arXiv:2606.10439, manifest id 94, Bucket 4):
// Proving test for the core mechanism in moe_router.cpp.

#include "moe_router.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] ASR MoE Dynamic Downsampling (arXiv:2606.10439, id 94)..." << std::endl;

    AsrDownsampleConfig cfg; cfg.enabled = true; cfg.max_factor = 4;
    assert(asr_moe_downsample_factor(0.0f, cfg) == 1);
    assert(asr_moe_downsample_factor(0.5f, cfg) == 2);
    assert(asr_moe_downsample_factor(1.0f, cfg) == 4);
    AsrDownsampleConfig off;
    assert(asr_moe_downsample_factor(1.0f, off) == 1);

    std::cout << "[PASS] ASR MoE Dynamic Downsampling (arXiv:2606.10439, id 94) passed!" << std::endl;
    return 0;
}
