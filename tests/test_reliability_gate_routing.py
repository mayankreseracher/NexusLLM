# Reliability-Gated Offloading (arXiv:2607.20481, manifest id 114, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] Reliability-Gated Offloading (arXiv:2607.20481, id 114)...")

    off = dp.ReliabilityGateRouter()
    assert off.offload_mask([0.5], 0.5) is None
    on = dp.ReliabilityGateRouter(dp.ReliabilityGateConfig(enabled=True))
    mask = on.offload_mask([0.9, 0.1, 0.5, 0.3], 0.5)
    assert mask == [False, True, False, True] and sum(mask) == 2
    assert on.offload_mask([0.9, 0.1], 0.0) == [False, False]

    print("[PASS] Reliability-Gated Offloading (arXiv:2607.20481, id 114) passed!")


if __name__ == "__main__":
    main()
