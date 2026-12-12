# Agentic Workflow DAG Scheduling (arXiv:2603.16104, manifest id 179, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] Agentic Workflow DAG Scheduling (arXiv:2603.16104, id 179)...")

    off = cb.AgenticWorkflowScheduler()
    assert off.topo_order(["a"], {}, {"a": 1.0}) is None
    on = cb.AgenticWorkflowScheduler(cb.AgenticWorkflowConfig(enabled=True))
    order = on.topo_order(["extract", "summarize", "answer", "log"], {"summarize": ["extract"], "answer": ["summarize"], "log": ["answer"]}, {"extract": 1.0, "summarize": 2.0, "answer": 1.0, "log": 0.1})
    assert order[0] == "extract" and order[-1] == "log" and len(order) == 4

    print("[PASS] Agentic Workflow DAG Scheduling (arXiv:2603.16104, id 179) passed!")


if __name__ == "__main__":
    main()
