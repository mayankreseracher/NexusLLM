# DistServe (arXiv:2401.09670, manifest id 130, Bucket 5):
# Proving test for Prefill-Decode Goodput-Optimized Disaggregation Planner (Sec. 3-4).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import DistServeConfig, DistServePlanner


def main():
    print("[Test] DistServe (arXiv:2401.09670, id 130) Planner...")

    # 1. Default-off check
    off_planner = DistServePlanner()
    assert off_planner.optimize_partition(8, 512, 128) is None

    # 2. Enabled: 8 workers, 512 prompt tokens, 128 decode tokens
    cfg = DistServeConfig(enabled=True, ttft_slo_ms=200.0, tpot_slo_ms=50.0)
    planner = DistServePlanner(cfg)
    plan = planner.optimize_partition(
        total_workers=8,
        avg_prompt_len=512,
        avg_decode_len=128,
        prefill_toks_per_ms=10.0,
        decode_toks_per_ms=0.2,
    )
    assert plan is not None
    assert plan["n_prefill"] + plan["n_decode"] == 8
    assert plan["ttft_ms"] <= 200.0
    assert plan["tpot_ms"] <= 50.0
    assert plan["goodput_rps"] > 0.0
    print(f"  Optimal split: P={plan['n_prefill']}, D={plan['n_decode']}, goodput={plan['goodput_rps']:.2f} req/s")
    print("[PASS] DistServe (arXiv:2401.09670, id 130) passed!")


if __name__ == "__main__":
    main()
