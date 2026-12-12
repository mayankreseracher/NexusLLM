# LUMEN (arXiv:2606.17787, manifest id 178, Bucket 7):
# Proving test for coordinated failure recovery in LLM serving (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import LumenRecoveryConfig, LumenRecoveryCoordinator


def main():
    print("[Test] LUMEN (arXiv:2606.17787, id 178) Failure Recovery...")

    failed = [{"id": "r1"}, {"id": "r2"}]
    healthy = [1, 2]

    # 1. Default-off check
    assert LumenRecoveryCoordinator().plan_recovery(failed, healthy) is None

    # 2. Enabled: r1 has KV replica -> KV_MIGRATE; r2 has no replica -> RECOMPUTE
    coord = LumenRecoveryCoordinator(LumenRecoveryConfig(enabled=True))
    plan = coord.plan_recovery(failed, healthy, replicated_kv_ids={"r1"})
    assert len(plan) == 2
    assert plan[0] == {"request_id": "r1", "target_worker": 1, "action": "KV_MIGRATE"}
    assert plan[1] == {"request_id": "r2", "target_worker": 2, "action": "RECOMPUTE"}

    print("[PASS] LUMEN (arXiv:2606.17787, id 178) passed!")


if __name__ == "__main__":
    main()
