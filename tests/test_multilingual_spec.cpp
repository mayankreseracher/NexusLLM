// Multilingual Speculation Length (arXiv:2605.30580, manifest id 86, Bucket 3):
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
    std::cout << "[Test] Multilingual Speculation Length (arXiv:2605.30580, id 86)..." << std::endl;

    MultilingualSpecConfig cfg; cfg.enabled = true; cfg.base_len = 10;
    assert(multilingual_spec_length("en", cfg) == 10);
    assert(multilingual_spec_length("zh", cfg) == 6);
    assert(multilingual_spec_length("ar", cfg) == 8);
    assert(multilingual_spec_length("xx", cfg) == 10);
    MultilingualSpecConfig off;
    assert(multilingual_spec_length("zh", off) == off.base_len);

    std::cout << "[PASS] Multilingual Speculation Length (arXiv:2605.30580, id 86) passed!" << std::endl;
    return 0;
}
