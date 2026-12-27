#include "tensor_parallel.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <thread>
#include <vector>

using namespace nexus;

#define NEXUS_CHECK(cond)                                                     \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__             \
                      << " failed: " << #cond << std::endl;                   \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

static void test_ring_allreduce_shape(size_t tp_size, size_t count) {
    RingThreadCommunicator comm(tp_size);
    std::vector<std::vector<float>> bufs(tp_size, std::vector<float>(count, 0.0f));
    std::vector<float> expected(count, 0.0f);

    for (size_t r = 0; r < tp_size; ++r) {
        for (size_t i = 0; i < count; ++i) {
            float v = static_cast<float>(r + 1) * 0.25f + static_cast<float>((i * 13 + r) % 17) * 0.1f;
            bufs[r][i] = v;
            expected[i] += v;
        }
    }

    std::vector<std::thread> threads;
    for (size_t r = 0; r < tp_size; ++r) {
        threads.emplace_back([&, r]() {
            comm.all_reduce_sum(static_cast<int>(r), bufs[r].data(), count);
            comm.all_reduce_sum(static_cast<int>(r), bufs[r].data(), count);
        });
    }
    for (auto& t : threads) t.join();

    float max_err = 0.0f;
    for (size_t r = 0; r < tp_size; ++r) {
        NEXUS_CHECK(std::memcmp(bufs[0].data(), bufs[r].data(), count * sizeof(float)) == 0);
        for (size_t i = 0; i < count; ++i) {
            float ref = expected[i] * static_cast<float>(tp_size);
            max_err = std::max(max_err, std::fabs(bufs[r][i] - ref));
        }
    }
    NEXUS_CHECK(max_err < 1e-3f);
    NEXUS_CHECK(comm.telemetry().allreduce_calls.load() == 2);
}

static void test_variable_allgather_and_broadcast(size_t tp_size) {
    RingThreadCommunicator comm(tp_size);
    std::vector<size_t> counts = { 34, 33, 33 };
    if (tp_size != 3) {
        counts.assign(tp_size, 17);
    }
    size_t total = std::accumulate(counts.begin(), counts.end(), size_t{0});

    std::vector<std::vector<float>> sends(tp_size);
    std::vector<float> expected;
    for (size_t r = 0; r < tp_size; ++r) {
        sends[r].resize(counts[r]);
        for (size_t i = 0; i < counts[r]; ++i) {
            float v = static_cast<float>(r * 1000 + i);
            sends[r][i] = v;
            expected.push_back(v);
        }
    }

    std::vector<std::vector<float>> recvs(tp_size, std::vector<float>(total, -1.0f));
    std::vector<std::vector<float>> bcast(tp_size, std::vector<float>(64, -1.0f));
    int root = static_cast<int>(tp_size > 1 ? 1 : 0);
    for (size_t i = 0; i < 64; ++i) {
        bcast[root][i] = static_cast<float>(i) * 1.5f;
    }

    std::vector<std::thread> threads;
    for (size_t r = 0; r < tp_size; ++r) {
        threads.emplace_back([&, r]() {
            comm.all_gather(static_cast<int>(r), sends[r].data(), counts[r], recvs[r].data(), counts);
            comm.broadcast(static_cast<int>(r), bcast[r].data(), 64, root);
        });
    }
    for (auto& t : threads) t.join();

    for (size_t r = 0; r < tp_size; ++r) {
        NEXUS_CHECK(recvs[r] == expected);
        for (size_t i = 0; i < 64; ++i) {
            NEXUS_CHECK(bcast[r][i] == bcast[root][i]);
        }
    }
}

int main() {
    std::cout << "[Test] Ring-AllReduce, Variable AllGather & Dynamic Collective Probe..." << std::endl;

    for (size_t tp : {size_t{2}, size_t{3}, size_t{4}, size_t{8}}) {
        test_ring_allreduce_shape(tp, 1);
        test_ring_allreduce_shape(tp, tp);
        test_ring_allreduce_shape(tp, 1027);
        test_variable_allgather_and_broadcast(tp);
    }

    auto nccl_comm = create_communicator(2, CollectiveBackendType::AUTO);
    NEXUS_CHECK(nccl_comm && nccl_comm->world_size() == 2);
    NEXUS_CHECK(std::string(nccl_comm->backend_name()).size() > 0);

    std::cout << "[PASS] Ring-AllReduce & Collectives verified across tp={2,3,4,8} (backend="
              << nccl_comm->backend_name() << ")" << std::endl;
    return 0;
}
