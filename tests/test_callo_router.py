# Callo (arXiv:2611.18459, manifest id 129, Bucket 5):
# Proving test for speculative decoding on invalidated KV under PD disaggregation (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import CalloConfig, CalloRecoveryRouter


def main():
    print("[Test] Callo (arXiv:2611.18459, id 129) Recovery Router...")

    # 1. Default-off check
    assert CalloRecoveryRouter().route_turn(False, True) is None

    # 2. Enabled: valid -> DIRECT_DECODE, invalidated+stale -> SPEC_ON_STALE_KV, cold -> FULL_PREFILL
    router = CalloRecoveryRouter(CalloConfig(enabled=True))
    assert router.route_turn(kv_valid=True, has_stale_kv=True) == "DIRECT_DECODE"
    assert router.route_turn(kv_valid=False, has_stale_kv=True) == "SPEC_ON_STALE_KV"
    assert router.route_turn(kv_valid=False, has_stale_kv=False) == "FULL_PREFILL"

    print("[PASS] Callo (arXiv:2611.18459, id 129) passed!")


if __name__ == "__main__":
    main()
