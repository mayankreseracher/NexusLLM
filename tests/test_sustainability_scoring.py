# Sustainability-Aware Serving (arXiv:2609.35569, manifest id 167, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] Sustainability-Aware Serving (arXiv:2609.35569, id 167)...")

    off = cb.SustainabilityScorer()
    assert off.score(1, 1, 1) is None
    on = cb.SustainabilityScorer(cb.SustainabilityConfig(enabled=True))
    cfgs = [{"energy_kwh": 10.0, "water_l": 0.0, "co2_kg": 5.0}, {"energy_kwh": 1.0, "water_l": 100.0, "co2_kg": 1.0}]
    assert on.select_best(cfgs) == 1

    print("[PASS] Sustainability-Aware Serving (arXiv:2609.35569, id 167) passed!")


if __name__ == "__main__":
    main()
