# Cold Start Analysis (arXiv:2606.07362, manifest id 158, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] Cold Start Analysis (arXiv:2606.07362, id 158)...")

    off = cb.ColdStartWarmupPlanner()
    assert off.preload_order({"a": 1}) is None
    on = cb.ColdStartWarmupPlanner(cb.ColdStartConfig(enabled=True))
    assert on.preload_order({"weights": 8000, "tokenizer": 10, "config": 1})[0] == "weights"
    assert on.ready_fraction(50, 100) == 0.5

    print("[PASS] Cold Start Analysis (arXiv:2606.07362, id 158) passed!")


if __name__ == "__main__":
    main()
