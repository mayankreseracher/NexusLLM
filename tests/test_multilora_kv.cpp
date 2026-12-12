// Test: Multi-LoRA and KV Cache Management (arXiv:2505.03756, manifest id 30, Bucket 1)
#include "paged_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

int main() {
    using namespace nexus;

    MultiLoRAKVConfig off_cfg;
    assert(!off_cfg.enabled);
    auto off_alloc = plan_multilora_kv_allocation({10, 20}, off_cfg);
    assert(off_alloc.lora_blocks == 0 && off_alloc.kv_blocks == 0 && off_alloc.admitted_requests == 0);

    MultiLoRAKVConfig cfg;
    cfg.enabled = true;
    cfg.total_gpu_blocks = 100;
    cfg.lora_reservation_ratio = 0.25f; // 25 LoRA, 75 KV

    auto alloc = plan_multilora_kv_allocation({30, 40, 20}, cfg);
    assert(alloc.lora_blocks == 25);
    assert(alloc.kv_blocks == 75);
    assert(alloc.admitted_requests == 2); // 30 + 40 = 70 <= 75; +20 = 90 > 75

    std::cout << "[PASS] Multi-LoRA & KV Cache Management (arXiv:2505.03756, id 30) passed!\n";
    return 0;
}
