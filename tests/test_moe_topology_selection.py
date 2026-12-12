# MoE Network Topology Selection (arXiv:2605.00254, manifest id 170, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] MoE Network Topology Selection (arXiv:2605.00254, id 170)...")

    off = cb.MoeTopologySelector()
    assert off.select(16, 1e6, 1e11, 1e-5) is None
    on = cb.MoeTopologySelector(cb.MoeTopologyConfig(enabled=True))
    assert on.select(16, 1e6, 1e11, 1e-4) == "MESH"
    assert on.select(2, 1e6, 1e11, 1e-4) == "RING"

    print("[PASS] MoE Network Topology Selection (arXiv:2605.00254, id 170) passed!")


if __name__ == "__main__":
    main()
