# Disaggregation Payoff Simulator (arXiv:2608.03741, manifest id 117, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] Disaggregation Payoff Simulator (arXiv:2608.03741, id 117)...")

    off = dp.DisaggregationPayoffSimulator()
    assert off.evaluate(1, 1, 0.1, 1.0) is None
    on = dp.DisaggregationPayoffSimulator(dp.DisaggPayoffConfig(enabled=True))
    r = on.evaluate(2.0, 3.0, 0.5, 2.0)
    assert r["pays_off"] is True and abs(r["gain_s"] - 1.5) < 1e-9
    r2 = on.evaluate(2.0, 3.0, 5.0, 0.1)
    assert r2["pays_off"] is False

    print("[PASS] Disaggregation Payoff Simulator (arXiv:2608.03741, id 117) passed!")


if __name__ == "__main__":
    main()
