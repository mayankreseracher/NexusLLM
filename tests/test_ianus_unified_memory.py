# IANUS (arXiv:2410.15008, manifest id 111, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] IANUS (arXiv:2410.15008, id 111)...")

    off = dp.IANUSMemoryPlanner()
    assert off.select_execution_site(1024) is None
    on = dp.IANUSMemoryPlanner(dp.IANUSConfig(enabled=True, pim_capacity_bytes=1024, npu_capacity_bytes=4096))
    assert on.select_execution_site(512) == "PIM"
    assert on.select_execution_site(2048) == "NPU"
    assert on.select_execution_site(10**9) == "NPU_SPILL"

    print("[PASS] IANUS (arXiv:2410.15008, id 111) passed!")


if __name__ == "__main__":
    main()
