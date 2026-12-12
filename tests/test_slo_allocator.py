# SLO-Aware Compute Resource Allocation (arXiv:2603.04716, manifest id 120, Bucket 5):
# Proving test for minimum (N_p, N_d) worker provisioning under TTFT/TPOT SLOs (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import SLOResourceConfig, SLOResourceAllocator


def main():
    print("[Test] SLO-Aware Resource Allocator (arXiv:2603.04716, id 120)...")

    # 1. Default-off check
    assert SLOResourceAllocator().min_workers(10.0, 100.0, 50, 20.0) is None

    # 2. Enabled: 10 req/s * 0.1s prefill = 1 P; 10 req/s * (50*0.02s=1.0s) decode = 10 D
    alloc = SLOResourceAllocator(SLOResourceConfig(enabled=True))
    assert alloc.min_workers(10.0, 100.0, 50, 20.0) == (1, 10)

    print("[PASS] SLO-Aware Resource Allocator (arXiv:2603.04716, id 120) passed!")


if __name__ == "__main__":
    main()
