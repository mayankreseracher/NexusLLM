// SpectrumQuant (arXiv:2610.20303, manifest id 58, Bucket 2):
// Proving test for spectral variance alignment + low-bit quantization (Sec. 3).

#include "quantization.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] SpectrumQuant (arXiv:2610.20303, id 58) Spectrum Alignment...\n";

    // Anisotropic spectrum: channel 0 has scale 10.0, others have scale 0.1
    std::vector<float> x = {10.0f, 0.1f, -0.1f, 0.1f};
    std::vector<float> scales = {10.0f, 0.1f, 0.1f, 0.1f};

    // 1. Default-off check
    {
        SpectrumQuantConfig off_cfg;
        assert(QuantizationKernel::spectrum_align_quantize(x, scales, off_cfg).empty());
    }

    // 2. Enabled: aligned values are {1.0, 1.0, -1.0, 1.0} -> exact 4-bit reconstruction
    SpectrumQuantConfig cfg;
    cfg.enabled = true;
    cfg.bits = 4;
    auto rec = QuantizationKernel::spectrum_align_quantize(x, scales, cfg);
    assert(rec.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        assert(std::fabs(rec[i] - x[i]) < 1e-4f);
    }

    std::cout << "[PASS] SpectrumQuant (arXiv:2610.20303, id 58) passed!\n";
    return 0;
}
