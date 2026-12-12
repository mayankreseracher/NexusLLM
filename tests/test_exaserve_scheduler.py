# ExaServe Hierarchical Scheduling (arXiv:2609.10812, manifest id 162, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] ExaServe Hierarchical Scheduling (arXiv:2609.10812, id 162)...")

    off = cb.ExaServeScheduler()
    assert off.assign_jobs([1.0], 2) is None
    on = cb.ExaServeScheduler(cb.ExaServeConfig(enabled=True))
    groups = on.assign_jobs([10.0, 9.0, 8.0, 1.0, 1.0], 2)
    loads = [sum([10.0, 9.0, 8.0, 1.0, 1.0][i] for i in g) for g in groups]
    assert max(loads) - min(loads) <= 9.0

    print("[PASS] ExaServe Hierarchical Scheduling (arXiv:2609.10812, id 162) passed!")


if __name__ == "__main__":
    main()
