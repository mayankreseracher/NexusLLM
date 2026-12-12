# Unified PD Aggregation/Disaggregation (arXiv:2508.01989, manifest id 122, Bucket 5):
# Proving test for adaptive aggregated vs disaggregated mode selection (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import UnifiedPDConfig, UnifiedPDScheduler


def main():
    print("[Test] Unified PD (arXiv:2508.01989, id 122) Mode Selection...")

    # 1. Default-off check
    assert UnifiedPDScheduler().select_mode(512, 128, 10.0) is None

    # 2. Enabled: short prompt + high KV transfer -> AGGREGATED; long prompt + low transfer -> DISAGGREGATED
    sched = UnifiedPDScheduler(UnifiedPDConfig(enabled=True, interference_factor=0.3))
    assert sched.select_mode(avg_prompt_len=32, avg_decode_len=64, kv_transfer_ms=50.0) == "AGGREGATED"
    assert sched.select_mode(avg_prompt_len=2048, avg_decode_len=128, kv_transfer_ms=5.0) == "DISAGGREGATED"

    print("[PASS] Unified PD (arXiv:2508.01989, id 122) passed!")


if __name__ == "__main__":
    main()
