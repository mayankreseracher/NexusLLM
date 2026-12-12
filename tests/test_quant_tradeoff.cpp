// Quantization Trade-off Selection (arXiv:2606.27205, manifest id 68, Bucket 2):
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
    std::cout << "[Test] Quantization Trade-off Selection (arXiv:2606.27205, id 68)..." << std::endl;

    std::vector<float> e = {0.1f, 0.5f, 0.3f}, l = {10.f, 1.f, 3.f}, en = {10.f, 1.f, 3.f};
    QuantTradeoffConfig cfg; cfg.enabled = true;
    assert(quant_tradeoff_select(e, l, en, cfg) == 1);
    QuantTradeoffConfig off;
    assert(quant_tradeoff_select(e, l, en, off) == -1);
    assert(quant_tradeoff_select(e, l, {1.f}, cfg) == -1);

    std::cout << "[PASS] Quantization Trade-off Selection (arXiv:2606.27205, id 68) passed!" << std::endl;
    return 0;
}
