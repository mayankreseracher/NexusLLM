# Cost-Efficiency over Heterogeneous GPUs (arXiv:2502.00722, manifest id 168, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] Cost-Efficiency over Heterogeneous GPUs (arXiv:2502.00722, id 168)...")

    off = cb.CostEfficiencyRanker()
    assert off.select_gpu([{"tok_per_s": 100.0, "hourly_cost": 1.0}], 50.0) is None
    on = cb.CostEfficiencyRanker(cb.CostEfficiencyConfig(enabled=True))
    gpus = [{"tok_per_s": 1000.0, "hourly_cost": 10.0}, {"tok_per_s": 2000.0, "hourly_cost": 12.0}, {"tok_per_s": 100.0, "hourly_cost": 0.5}]
    assert on.select_gpu(gpus, 500.0) == 1

    print("[PASS] Cost-Efficiency over Heterogeneous GPUs (arXiv:2502.00722, id 168) passed!")


if __name__ == "__main__":
    main()
