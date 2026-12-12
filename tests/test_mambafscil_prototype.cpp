// Mamba-FSCIL Prototype Classification (arXiv:2407.06136, manifest id 152, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] Mamba-FSCIL Prototype Classification (arXiv:2407.06136, id 152)..." << std::endl;

    FscilConfig cfg; cfg.enabled = true;
    assert(fscil_predict_prototype({1.f, 0.f}, {1.f, 0.f, 0.f, 1.f}, 2, cfg) == 0);
    assert(fscil_predict_prototype({0.f, 1.f}, {1.f, 0.f, 0.f, 1.f}, 2, cfg) == 1);
    FscilConfig off;
    assert(fscil_predict_prototype({1.f, 0.f}, {1.f, 0.f}, 2, off) == -1);

    std::cout << "[PASS] Mamba-FSCIL Prototype Classification (arXiv:2407.06136, id 152) passed!" << std::endl;
    return 0;
}
