# Power-Aware PD Provisioning (arXiv:2609.24639, manifest id 124, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] Power-Aware PD Provisioning (arXiv:2609.24639, id 124)...")

    off = dp.PowerAwareProvisioner()
    assert off.provision(1000, 100, 100, 10, 10, 4, 4) is None
    on = dp.PowerAwareProvisioner(dp.PowerAwareConfig(enabled=True))
    r = on.provision(250, 100, 100, 20, 10, 10, 10)
    assert r["power_w"] <= 250 and r["prefill_units"] == 2 and r["decode_units"] == 0

    print("[PASS] Power-Aware PD Provisioning (arXiv:2609.24639, id 124) passed!")


if __name__ == "__main__":
    main()
