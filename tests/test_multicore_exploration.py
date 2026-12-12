# Multi-core Architecture Exploration (arXiv:2510.05632, manifest id 156, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] Multi-core Architecture Exploration (arXiv:2510.05632, id 156)...")

    off = cb.MulticoreArchitectureExplorer()
    assert off.select_core_count(100.0, 16) is None
    on = cb.MulticoreArchitectureExplorer(cb.MulticoreExploreConfig(enabled=True, sync_overhead_s_per_core=0.5))
    c = on.select_core_count(100.0, 64)
    assert 1 <= c <= 64 and on.modeled_latency(100.0, c) <= on.modeled_latency(100.0, 1)
    big = cb.MulticoreArchitectureExplorer(cb.MulticoreExploreConfig(enabled=True, sync_overhead_s_per_core=0.0))
    assert big.select_core_count(100.0, 16) == 16

    print("[PASS] Multi-core Architecture Exploration (arXiv:2510.05632, id 156) passed!")


if __name__ == "__main__":
    main()
