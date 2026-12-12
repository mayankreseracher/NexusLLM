# GPU-PNM Shared DRAM (arXiv:2610.26131, manifest id 127, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] GPU-PNM Shared DRAM (arXiv:2610.26131, id 127)...")

    off = dp.GpuPnmSharingPlanner()
    assert off.plan(100, 60, 60) is None
    on = dp.GpuPnmSharingPlanner(dp.GpuPnmConfig(enabled=True))
    assert on.plan(100, 60, 60) == {"hbm_bytes": 60, "pnm_bytes": 40, "unplaced_bytes": 0}
    assert on.plan(200, 60, 60)["unplaced_bytes"] == 80

    print("[PASS] GPU-PNM Shared DRAM (arXiv:2610.26131, id 127) passed!")


if __name__ == "__main__":
    main()
