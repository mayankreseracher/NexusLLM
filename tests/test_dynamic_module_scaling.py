# Dynamic Module Scaling (arXiv:2507.18006, manifest id 175, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] Dynamic Module Scaling (arXiv:2507.18006, id 175)...")

    off = cb.DynamicModuleScaler()
    assert off.scale_replicas({"prefill": 10.0}, 10.0) is None
    on = cb.DynamicModuleScaler(cb.DynamicModuleScalingConfig(enabled=True, max_scale=4.0))
    assert on.scale_replicas({"prefill": 10.0, "decode": 35.0, "attn": 1.0}, 10.0) == {"prefill": 1, "decode": 4, "attn": 1}

    print("[PASS] Dynamic Module Scaling (arXiv:2507.18006, id 175) passed!")


if __name__ == "__main__":
    main()
