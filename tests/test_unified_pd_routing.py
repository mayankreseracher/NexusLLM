# Unified PD Routing (arXiv:2612.14893, manifest id 119, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] Unified PD Routing (arXiv:2612.14893, id 119)...")

    off = dp.UnifiedPdRouter()
    assert off.route(1000, 10) is None
    on = dp.UnifiedPdRouter(dp.UnifiedPdRouteConfig(enabled=True, disagg_prompt_fraction=0.25))
    assert on.route(1000, 10) == "DISAGGREGATED"
    assert on.route(10, 1000) == "COLOCATED"

    print("[PASS] Unified PD Routing (arXiv:2612.14893, id 119) passed!")


if __name__ == "__main__":
    main()
