# Preble (arXiv:2407.00023, manifest id 173, Bucket 7):
# Proving test for prefix-aware load-balanced prompt scheduling (Sec. 4).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import PrebleConfig, PreblePromptScheduler


def main():
    print("[Test] Preble (arXiv:2407.00023, id 173) Prompt Scheduler...")

    # 1. Default-off check
    off_sched = PreblePromptScheduler()
    assert off_sched.select_worker([0.9, 0.1], [1.0, 1.0]) is None

    # 2. Enabled: balanced load -> picks worker 0 with 0.9 prefix hit
    sched = PreblePromptScheduler(PrebleConfig(enabled=True, load_weight=0.5))
    assert sched.select_worker([0.9, 0.1], [2.0, 2.0]) == 0

    # 3. Worker 0 overloaded -> spills to worker 1
    assert sched.select_worker([0.5, 0.4], [100.0, 1.0]) == 1

    print("[PASS] Preble (arXiv:2407.00023, id 173) passed!")


if __name__ == "__main__":
    main()
