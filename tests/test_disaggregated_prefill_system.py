# Disaggregated Prefill System (arXiv:2509.17542, manifest id 134, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] Disaggregated Prefill System (arXiv:2509.17542, id 134)...")

    off = dp.PdDisaggregationPlanner()
    assert off.plan(100, 10, 1000, 100, 0.1) is None
    on = dp.PdDisaggregationPlanner(dp.PdSystemConfig(enabled=True))
    r = on.plan(1000, 100, 1000, 100, 0.5)
    assert abs(r["total_latency_s"] - 2.5) < 1e-9 and r["stages"][0][0] == "PREFILL"

    print("[PASS] Disaggregated Prefill System (arXiv:2509.17542, id 134) passed!")


if __name__ == "__main__":
    main()
