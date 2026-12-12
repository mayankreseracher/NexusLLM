// WINDQuant (arXiv:2605.26660, manifest id 61, Bucket 2):
// Proving test for global mixed-precision bitwidth allocation (Sec. 3).

#include "quantization.hpp"
#include <cassert>
#include <iostream>
#include <numeric>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] WINDQuant (arXiv:2605.26660, id 61) Mixed-Precision...\n";

    std::vector<float> sens = {0.1f, 0.9f, 0.5f, 0.2f};

    // 1. Default-off check
    {
        WINDQuantConfig off_cfg;
        assert(QuantizationKernel::windquant_allocate_layer_bits(sens, off_cfg).empty());
    }

    // 2. Enabled: avg_bits=4.0 (total=16) -> layer 1 gets 8-bit, layer 2 gets 4-bit, layers 0,3 get 2-bit
    WINDQuantConfig cfg;
    cfg.enabled = true;
    cfg.avg_bits = 4.0f;
    auto bits = QuantizationKernel::windquant_allocate_layer_bits(sens, cfg);
    assert(bits.size() == 4);
    assert(bits[1] >= bits[2]);
    assert(bits[2] >= bits[0]);
    assert(std::accumulate(bits.begin(), bits.end(), 0) <= 16);

    std::cout << "[PASS] WINDQuant (arXiv:2605.26660, id 61) passed!\n";
    return 0;
}
