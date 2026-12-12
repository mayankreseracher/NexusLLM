# Kalypso Relational Serving (arXiv:2607.23815, manifest id 160, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] Kalypso Relational Serving (arXiv:2607.23815, id 160)...")

    off = cb.KalypsoRelationalPlanner()
    assert off.group_by_prefix(["a"]) is None
    on = cb.KalypsoRelationalPlanner(cb.KalypsoConfig(enabled=True))
    g = on.group_by_prefix(["p1", "p2", "p1", "p1", "p2"])
    assert g == {"p1": [0, 2, 3], "p2": [1, 4]}

    print("[PASS] Kalypso Relational Serving (arXiv:2607.23815, id 160) passed!")


if __name__ == "__main__":
    main()
