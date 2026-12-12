# Split-Decode Evaluator (arXiv:2611.08299, manifest id 133, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] Split-Decode Evaluator (arXiv:2611.08299, id 133)...")

    off = dp.SplitDecodeEvaluator()
    assert off.evaluate(100, 0.001, 0.01) is None
    on = dp.SplitDecodeEvaluator(dp.SplitDecodeConfig(enabled=True))
    assert on.evaluate(100, 0.001, 0.01)["should_split"] is True
    assert on.evaluate(100, 0.01, 0.001)["should_split"] is False

    print("[PASS] Split-Decode Evaluator (arXiv:2611.08299, id 133) passed!")


if __name__ == "__main__":
    main()
