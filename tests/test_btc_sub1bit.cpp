// BTC-LLM (arXiv:2506.12040, manifest id 62, Bucket 2):
// Proving test for sub-1-bit binary codebook quantization (Sec. 3).

#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] BTC-LLM (arXiv:2506.12040, id 62) Sub-1-Bit Quantization...\n";

    std::vector<float> w = {0.5f, -0.5f, 0.5f, -0.5f};
    std::vector<std::vector<float>> codebook = {
        {1.0f,  1.0f, 1.0f,  1.0f},
        {1.0f, -1.0f, 1.0f, -1.0f}
    };

    // 1. Default-off check
    {
        BtcLlmConfig off_cfg;
        assert(QuantizationKernel::btc_sub1bit_quantize(w, codebook, off_cfg).empty());
    }

    // 2. Enabled: matches codebook[1] with alpha=0.5 -> exact reconstruction
    BtcLlmConfig cfg;
    cfg.enabled = true;
    cfg.block_size = 4;
    auto rec = QuantizationKernel::btc_sub1bit_quantize(w, codebook, cfg);
    assert(rec.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        assert(std::fabs(rec[i] - w[i]) < 1e-5f);
    }

    std::cout << "[PASS] BTC-LLM (arXiv:2506.12040, id 62) passed!\n";
    return 0;
}
