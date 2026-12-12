# DUET Layer Placement (arXiv:2603.15530, manifest id 125, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] DUET Layer Placement (arXiv:2603.15530, id 125)...")

    off = dp.DuetLayerPlacer()
    assert off.place(["SSM"]) is None
    on = dp.DuetLayerPlacer(dp.DuetConfig(enabled=True))
    assert on.place(["MAMBA", "ATTENTION", "ssm", "MLP"]) == ["PREFILL_NODE", "DECODE_NODE", "PREFILL_NODE", "DECODE_NODE"]

    print("[PASS] DUET Layer Placement (arXiv:2603.15530, id 125) passed!")


if __name__ == "__main__":
    main()
