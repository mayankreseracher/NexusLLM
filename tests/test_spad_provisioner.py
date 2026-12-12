# SPAD Provisioning (arXiv:2510.08544, manifest id 118, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] SPAD Provisioning (arXiv:2510.08544, id 118)...")

    off = dp.SpadProvisioner()
    assert off.provision(100, 50, 10, 25, 16) is None
    on = dp.SpadProvisioner(dp.SpadConfig(enabled=True))
    assert on.provision(100, 50, 10, 25, 16) == {"prefill_units": 10, "decode_units": 2}
    assert on.provision(0, 0, 10, 25, 16) == {"prefill_units": 0, "decode_units": 0}

    print("[PASS] SPAD Provisioning (arXiv:2510.08544, id 118) passed!")


if __name__ == "__main__":
    main()
