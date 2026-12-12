# ELDR (arXiv:2607.00466, manifest id 135, Bucket 5):
# Proving test for expert-locality-aware decode routing in PD-disaggregated MoE serving (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import ELDRConfig, ELDRDecodeRouter


def main():
    print("[Test] ELDR (arXiv:2607.00466, id 135) Decode Router...")

    pred = {1, 2, 3, 4}
    node_caches = [{5, 6, 7}, {1, 2, 3, 8}]
    loads = [2.0, 2.0]

    # 1. Default-off check
    assert ELDRDecodeRouter().select_decode_node(pred, node_caches, loads) is None

    # 2. Enabled: node 1 has 3/4 expert overlap -> selected
    router = ELDRDecodeRouter(ELDRConfig(enabled=True, locality_weight=0.7))
    assert router.select_decode_node(pred, node_caches, loads) == 1

    print("[PASS] ELDR (arXiv:2607.00466, id 135) passed!")


if __name__ == "__main__":
    main()
