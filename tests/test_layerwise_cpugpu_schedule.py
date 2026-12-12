# Layer-wise CPU-GPU Scheduling (arXiv:2611.01393, manifest id 112, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] Layer-wise CPU-GPU Scheduling (arXiv:2611.01393, id 112)...")

    off = dp.LayerwiseCpuGpuScheduler()
    assert off.plan([10, 10]) is None
    on = dp.LayerwiseCpuGpuScheduler(dp.LayerwiseCpuGpuConfig(enabled=True, gpu_budget_bytes=25))
    assert on.plan([10, 10, 10, 10]) == [True, True, False, False]
    assert on.plan([]) == []

    print("[PASS] Layer-wise CPU-GPU Scheduling (arXiv:2611.01393, id 112) passed!")


if __name__ == "__main__":
    main()
