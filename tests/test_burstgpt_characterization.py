# BurstGPT Workload Characterization (arXiv:2401.17644, manifest id 164, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] BurstGPT Workload Characterization (arXiv:2401.17644, id 164)...")

    off = cb.BurstGptCharacterizer()
    assert off.characterize([1.0]) is None
    on = cb.BurstGptCharacterizer(cb.BurstGptConfig(enabled=True))
    r = on.characterize([10.0, 10.0, 10.0, 40.0])
    assert r["peak_to_mean"] > 2.0 and r["cv"] > 0.5
    steady = on.characterize([5.0, 5.0, 5.0])
    assert steady["peak_to_mean"] == 1.0 and steady["cv"] == 0.0

    print("[PASS] BurstGPT Workload Characterization (arXiv:2401.17644, id 164) passed!")


if __name__ == "__main__":
    main()
