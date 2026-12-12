# Attention-FFN Dissection Placement (arXiv:2607.25498, manifest id 136, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] Attention-FFN Dissection Placement (arXiv:2607.25498, id 136)...")

    off = dp.AttentionFfnPlacer()
    assert off.plan(["ATTENTION"]) is None
    on = dp.AttentionFfnPlacer(dp.AttnFfnConfig(enabled=True))
    assert on.plan(["ATTENTION", "FFN", "MLP", "NORM"]) == {"ATTENTION_NODE": 1, "FFN_NODE": 2, "OTHER_NODE": 1}

    print("[PASS] Attention-FFN Dissection Placement (arXiv:2607.25498, id 136) passed!")


if __name__ == "__main__":
    main()
