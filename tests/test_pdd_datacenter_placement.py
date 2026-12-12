# PDD Datacenter Placement (arXiv:2609.13161, manifest id 126, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] PDD Datacenter Placement (arXiv:2609.13161, id 126)...")

    off = dp.PddDatacenterPlacer()
    assert off.place({"a": 1.0}, {"a": 1.0}) is None
    on = dp.PddDatacenterPlacer(dp.PddConfig(enabled=True))
    assert on.place({"near": 2.0, "far": 1.0}, {"near": 0.1, "far": 5.0}) == "near"

    print("[PASS] PDD Datacenter Placement (arXiv:2609.13161, id 126) passed!")


if __name__ == "__main__":
    main()
