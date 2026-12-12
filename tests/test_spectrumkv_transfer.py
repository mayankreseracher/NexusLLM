# SpectrumKV (arXiv:2606.08635, manifest id 138, Bucket 5):
# Proving test for per-token mixed-precision KV cache transfer (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import SpectrumKVConfig, SpectrumKVTransferPlanner


def main():
    print("[Test] SpectrumKV (arXiv:2606.08635, id 138) Transfer Planner...")

    scores = [0.1, 0.9, 0.2, 0.3]

    # 1. Default-off check
    assert SpectrumKVTransferPlanner().assign_transfer_bits(scores) is None

    # 2. Enabled: top 25% (token 1) -> 16-bit, others -> 4-bit (28 bits vs 64 bits FP16)
    planner = SpectrumKVTransferPlanner(SpectrumKVConfig(enabled=True, high_prec_ratio=0.25))
    bits = planner.assign_transfer_bits(scores)
    assert bits == [4, 16, 4, 4]
    assert sum(bits) < 16 * len(scores) * 0.5

    print("[PASS] SpectrumKV (arXiv:2606.08635, id 138) passed!")


if __name__ == "__main__":
    main()
