# BucketServe (arXiv:2507.17120, manifest id 157, Bucket 7):
# Proving test for bucket-based dynamic batching and padding waste reduction.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import BucketServeConfig, BucketServeScheduler


def padding_waste(batches):
    waste = 0
    for batch in batches:
        max_len = max(r["length"] for r in batch)
        waste += sum(max_len - r["length"] for r in batch)
    return waste


def main():
    print("[Test] BucketServe (arXiv:2507.17120, id 157) Scheduler...")

    requests = [
        {"id": 1, "length": 32},
        {"id": 2, "length": 1800},
        {"id": 3, "length": 64},
        {"id": 4, "length": 1500},
    ]

    # 1. Default-off check
    off_sched = BucketServeScheduler()
    assert off_sched.form_batches(requests) == []

    # 2. Enabled: forms 2 buckets ([32, 64] and [1500, 1800])
    cfg = BucketServeConfig(enabled=True, bucket_boundaries=(128, 512, 2048), max_batch_size=2)
    sched = BucketServeScheduler(cfg)
    batches = sched.form_batches(requests)
    assert len(batches) == 2

    # Naive arrival-order batching ([32, 1800] and [64, 1500]) has huge padding waste
    naive_batches = [requests[0:2], requests[2:4]]
    assert padding_waste(batches) < padding_waste(naive_batches)
    print(f"  BucketServe waste={padding_waste(batches)} vs Naive waste={padding_waste(naive_batches)}")
    print("[PASS] BucketServe (arXiv:2507.17120, id 157) passed!")


if __name__ == "__main__":
    main()
