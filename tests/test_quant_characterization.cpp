// Systematic Quantization Characterization (arXiv:2508.16712, manifest id 56, Bucket 2):
// Proving test for the core mechanism in quantization.cpp.

#include "quantization.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

static double mse_of(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { double d = (double)a[i] - (double)b[i]; e += d * d; }
    return e / (double)a.size();
}

int main() {
    std::cout << "[Test] Systematic Quantization Characterization (arXiv:2508.16712, id 56)..." << std::endl;

    std::vector<float> w = {0.1f, -0.4f, 0.9f, -1.7f, 0.33f, 2.4f, -0.8f, 0.05f};
    QuantCharConfig off;
    assert(quant_characterization_errors(w, off).empty());
    assert(quant_characterization_select_bits(w, off) == 0);
    QuantCharConfig cfg; cfg.enabled = true;
    auto errs = quant_characterization_errors(w, cfg);
    assert(errs.size() == 4 && errs[0] > errs[1] && errs[1] > errs[2] && errs[2] > errs[3]);
    assert(quant_characterization_select_bits(w, cfg) == 8);

    std::cout << "[PASS] Systematic Quantization Characterization (arXiv:2508.16712, id 56) passed!" << std::endl;
    return 0;
}
