# Prorsa (arXiv:2610.16592, manifest id 116, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] Prorsa (arXiv:2610.16592, id 116)...")

    off = dp.ProrsaAllocator()
    assert off.allocate(8, 3.0, 1.0) is None
    on = dp.ProrsaAllocator(dp.ProrsaConfig(enabled=True))
    a = on.allocate(8, 3.0, 1.0)
    assert a == {"rollout_workers": 6, "train_workers": 2}
    b = on.allocate(4, 0.0, 0.0)
    assert b["rollout_workers"] + b["train_workers"] == 4

    print("[PASS] Prorsa (arXiv:2610.16592, id 116) passed!")


if __name__ == "__main__":
    main()
