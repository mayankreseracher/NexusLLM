// RWKV Point-Cloud Mixing (arXiv:2511.09878, manifest id 144, Bucket 6):
// Proving test for the core mechanism in ssm_gdn.cpp.

#include "ssm_gdn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] RWKV Point-Cloud Mixing (arXiv:2511.09878, id 144)..." << std::endl;

    std::vector<float> f = {0.f, 10.f, 20.f};
    std::vector<std::vector<size_t>> nb = {{1}, {0, 2}, {1}};
    PointCloudMixConfig cfg; cfg.enabled = true;
    auto y = pointcloud_neighbor_mix(f, 1, nb, cfg);
    assert(std::fabs(y[0] - 5.f) < 1e-6f && std::fabs(y[1] - 10.f) < 1e-6f && std::fabs(y[2] - 15.f) < 1e-6f);
    PointCloudMixConfig off;
    assert(pointcloud_neighbor_mix(f, 1, nb, off) == f);

    std::cout << "[PASS] RWKV Point-Cloud Mixing (arXiv:2511.09878, id 144) passed!" << std::endl;
    return 0;
}
