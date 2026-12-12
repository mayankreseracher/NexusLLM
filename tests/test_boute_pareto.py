# BOute Multi-Objective Selection (arXiv:2602.10729, manifest id 180, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] BOute Multi-Objective Selection (arXiv:2602.10729, id 180)...")

    off = cb.BouteParetoSelector()
    assert off.pareto_frontier([{"cost": 1.0, "latency": 1.0}]) is None
    on = cb.BouteParetoSelector(cb.BouteConfig(enabled=True))
    cfgs = [{"cost": 1.0, "latency": 10.0}, {"cost": 2.0, "latency": 5.0}, {"cost": 3.0, "latency": 6.0}]
    assert on.pareto_frontier(cfgs) == [0, 1]

    print("[PASS] BOute Multi-Objective Selection (arXiv:2602.10729, id 180) passed!")


if __name__ == "__main__":
    main()
