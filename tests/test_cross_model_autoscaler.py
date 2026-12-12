# Cross-Model Autoscaling (arXiv:2609.29160, manifest id 172, Bucket 7):
# Proving test for shared-GPU-budget autoscaling across co-hosted models (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import CrossModelAutoscaleConfig, CrossModelAutoscaler


def main():
    print("[Test] Cross-Model Autoscaler (arXiv:2609.29160, id 172)...")

    demands = {"llama_8b": 10.0, "qwen_32b": 90.0}

    # 1. Default-off check
    assert CrossModelAutoscaler().allocate_gpus(8, demands) is None

    # 2. Enabled: 8 GPUs -> qwen_32b gets strictly more GPUs than llama_8b, sum == 8
    scaler = CrossModelAutoscaler(CrossModelAutoscaleConfig(enabled=True))
    alloc = scaler.allocate_gpus(8, demands)
    assert alloc["qwen_32b"] > alloc["llama_8b"]
    assert sum(alloc.values()) == 8

    print("[PASS] Cross-Model Autoscaler (arXiv:2609.29160, id 172) passed!")


if __name__ == "__main__":
    main()
