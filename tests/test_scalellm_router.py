# ScaleLLM (arXiv:2408.00008, manifest id 166, Bucket 7):
# Proving test for token-budgeted continuous batching with decode-first admission (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import ScaleLLMConfig, ScaleLLMBudgetRouter


def main():
    print("[Test] ScaleLLM (arXiv:2408.00008, id 166) Budget Router...")

    decodes = [{"id": "d1", "tokens": 100}, {"id": "d2", "tokens": 100}]
    prefills = [{"id": "p1", "tokens": 500}, {"id": "p2", "tokens": 500}]

    # 1. Default-off check
    assert ScaleLLMBudgetRouter().admit_batch(decodes, prefills) is None

    # 2. Enabled: max_batch_tokens=800 -> admits d1, d2 (200) + p1 (500) = 700; skips p2
    router = ScaleLLMBudgetRouter(ScaleLLMConfig(enabled=True, max_batch_tokens=800))
    admitted = router.admit_batch(decodes, prefills)
    assert [r["id"] for r in admitted] == ["d1", "d2", "p1"]

    print("[PASS] ScaleLLM (arXiv:2408.00008, id 166) passed!")


if __name__ == "__main__":
    main()
