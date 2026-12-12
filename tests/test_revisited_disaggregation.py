# Revisited Disaggregation Evaluator (arXiv:2601.08833, manifest id 137, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] Revisited Disaggregation Evaluator (arXiv:2601.08833, id 137)...")

    off = dp.RevisitedDisaggregationEvaluator()
    assert off.evaluate(1, 100, 1, 100) is None
    on = dp.RevisitedDisaggregationEvaluator(dp.RevisitedDisaggConfig(enabled=True, energy_weight=0.5))
    r = on.evaluate(10.0, 1000.0, 5.0, 1000.0)
    assert r["prefer_disaggregated"] is True
    r2 = on.evaluate(5.0, 1000.0, 10.0, 1000.0)
    assert r2["prefer_disaggregated"] is False

    print("[PASS] Revisited Disaggregation Evaluator (arXiv:2601.08833, id 137) passed!")


if __name__ == "__main__":
    main()
