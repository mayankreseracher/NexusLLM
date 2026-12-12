# Cronus Partial Disaggregation (arXiv:2509.17357, manifest id 132, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] Cronus Partial Disaggregation (arXiv:2509.17357, id 132)...")

    off = dp.CronusPartialSplitPlanner()
    assert off.plan(10, 0.3) is None
    on = dp.CronusPartialSplitPlanner(dp.CronusConfig(enabled=True))
    assert on.plan(10, 0.3) == [False] * 7 + [True] * 3
    assert on.plan(4, 0.0) == [False] * 4

    print("[PASS] Cronus Partial Disaggregation (arXiv:2509.17357, id 132) passed!")


if __name__ == "__main__":
    main()
