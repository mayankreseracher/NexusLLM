# Tropical SLO-Aware Routing (arXiv:2606.16264, manifest id 163, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] Tropical SLO-Aware Routing (arXiv:2606.16264, id 163)...")

    off = cb.TropicalSloRouter()
    assert off.select_worker([0.0], 1.0, 10.0) is None
    on = cb.TropicalSloRouter(cb.TropicalConfig(enabled=True))
    assert on.select_worker([0.0, 5.0, 9.0], 1.0, 10.0) == 2
    assert on.select_worker([9.5], 1.0, 10.0) is None

    print("[PASS] Tropical SLO-Aware Routing (arXiv:2606.16264, id 163) passed!")


if __name__ == "__main__":
    main()
