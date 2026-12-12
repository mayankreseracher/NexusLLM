# PPD Multi-turn Ordering (arXiv:2603.13358, manifest id 131, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] PPD Multi-turn Ordering (arXiv:2603.13358, id 131)...")

    off = dp.PpdTurnOrderer()
    assert off.order_turns([]) is None
    on = dp.PpdTurnOrderer(dp.PpdConfig(enabled=True))
    turns = [{"total_tokens": 1000, "cached_tokens": 900}, {"total_tokens": 100, "cached_tokens": 0}, {"total_tokens": 500, "cached_tokens": 500}]
    assert on.order_turns(turns) == [2, 0, 1]

    print("[PASS] PPD Multi-turn Ordering (arXiv:2603.13358, id 131) passed!")


if __name__ == "__main__":
    main()
