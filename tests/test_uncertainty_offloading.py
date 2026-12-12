# Uncertainty-Gated Offloading (arXiv:2602.07958, manifest id 113, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] Uncertainty-Gated Offloading (arXiv:2602.07958, id 113)...")

    off = dp.UncertaintyOffloader()
    assert off.local_mask([0.9]) is None
    on = dp.UncertaintyOffloader(dp.UncertaintyOffloadConfig(enabled=True, uncertainty_threshold=0.7))
    assert on.local_mask([0.9, 0.2, 0.7]) == [True, False, True]

    print("[PASS] Uncertainty-Gated Offloading (arXiv:2602.07958, id 113) passed!")


if __name__ == "__main__":
    main()
