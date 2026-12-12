# Workload Drift Detection (arXiv:2608.13573, manifest id 177, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] Workload Drift Detection (arXiv:2608.13573, id 177)...")

    off = cb.WorkloadDriftDetector()
    assert off.detect_drift(100.0, 10.0, [100.0]) is None
    on = cb.WorkloadDriftDetector(cb.WorkloadDriftConfig(enabled=True, z_threshold=3.0))
    assert on.detect_drift(100.0, 10.0, [100.0] * 10)["drifted"] is False
    assert on.detect_drift(100.0, 10.0, [200.0] * 10)["drifted"] is True

    print("[PASS] Workload Drift Detection (arXiv:2608.13573, id 177) passed!")


if __name__ == "__main__":
    main()
