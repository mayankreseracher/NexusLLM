# Token Latency Fairness (arXiv:2609.18112, manifest id 169, Bucket 7):
# Proving test for multi-tenant performance isolation (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import FairnessConfig, MultiTenantFairScheduler


def main():
    print("[Test] Token Latency Fairness (arXiv:2609.18112, id 169)...")

    reqs = [
        {"id": "req_a", "tenant_id": "tenant_a"},
        {"id": "req_b", "tenant_id": "tenant_b"},
    ]

    # 1. Default-off check
    assert MultiTenantFairScheduler().schedule_fair(reqs) is None

    # 2. Enabled: tenant_a served 1000 tokens, tenant_b served 10 -> tenant_b scheduled first
    sched = MultiTenantFairScheduler(FairnessConfig(enabled=True))
    sched.record_served("tenant_a", 1000)
    sched.record_served("tenant_b", 10)
    ordered = sched.schedule_fair(reqs)
    assert [r["id"] for r in ordered] == ["req_b", "req_a"]

    print("[PASS] Token Latency Fairness (arXiv:2609.18112, id 169) passed!")


if __name__ == "__main__":
    main()
