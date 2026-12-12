# PDTrim (arXiv:2509.04467, manifest id 121, Bucket 5):
# Proving test for targeted KV-cache pruning prior to PD transfer (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import PDTrimConfig, PDTrimPruner


def main():
    print("[Test] PDTrim (arXiv:2509.04467, id 121) Pruner...")

    scores = [0.1, 0.9, 0.2, 0.8]

    # 1. Default-off check
    assert PDTrimPruner().prune_for_transfer(scores) is None

    # 2. Enabled: keep_ratio=0.5 -> keeps top-2 {1, 3}
    pruner = PDTrimPruner(PDTrimConfig(enabled=True, keep_ratio=0.5))
    assert pruner.prune_for_transfer(scores) == [1, 3]

    print("[PASS] PDTrim (arXiv:2509.04467, id 121) passed!")


if __name__ == "__main__":
    main()
