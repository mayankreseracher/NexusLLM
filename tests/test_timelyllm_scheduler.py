# TimelyLLM (arXiv:2412.18695, manifest id 174, Bucket 7):
# Proving test for urgency-based segmented EDF scheduling (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import TimelyLLMConfig, TimelyLLMScheduler


def main():
    print("[Test] TimelyLLM (arXiv:2412.18695, id 174) Scheduler...")

    reqs = [
        {"id": "bg_chat", "deadline_ms": 500.0, "est_exec_ms": 50.0},
        {"id": "robot_ctrl", "deadline_ms": 40.0, "est_exec_ms": 20.0},
        {"id": "planner", "deadline_ms": 150.0, "est_exec_ms": 30.0},
    ]

    # 1. Default-off check
    assert TimelyLLMScheduler().schedule_by_urgency(reqs) is None

    # 2. Enabled: robot_ctrl (slack=20) -> planner (slack=120) -> bg_chat (slack=450)
    sched = TimelyLLMScheduler(TimelyLLMConfig(enabled=True))
    ordered = sched.schedule_by_urgency(reqs)
    assert [r["id"] for r in ordered] == ["robot_ctrl", "planner", "bg_chat"]

    print("[PASS] TimelyLLM (arXiv:2412.18695, id 174) passed!")


if __name__ == "__main__":
    main()
