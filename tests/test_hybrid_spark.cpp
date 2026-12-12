// Hybrid Spark (arXiv:2611.05611, manifest id 74, Bucket 3):
// Proving test for content-adaptive drafter selection (Sec. 3).

#include "spec_attn.hpp"
#include <cassert>
#include <iostream>

using namespace nexus;

int main() {
    std::cout << "[Test] Hybrid Spark (arXiv:2611.05611, id 74) Drafter Selection...\n";

    // 1. Default-off check
    {
        HybridSparkConfig off_cfg;
        assert(hybrid_spark_select_drafter(0.5f, off_cfg) == "NONE");
    }

    // 2. Enabled: low entropy -> LIGHTWEIGHT, high entropy -> NEURAL
    HybridSparkConfig cfg;
    cfg.enabled = true;
    cfg.entropy_threshold = 1.5f;
    assert(hybrid_spark_select_drafter(0.8f, cfg) == "LIGHTWEIGHT");
    assert(hybrid_spark_select_drafter(2.2f, cfg) == "NEURAL");

    std::cout << "[PASS] Hybrid Spark (arXiv:2611.05611, id 74) passed!\n";
    return 0;
}
