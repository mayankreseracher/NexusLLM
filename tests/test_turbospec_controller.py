# TurboSpec (arXiv:2406.14066, manifest id 171, Bucket 7):
# Proving test for closed-loop speculation length (gamma) control (Sec. 4).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import TurboSpecConfig, TurboSpecController


def main():
    print("[Test] TurboSpec (arXiv:2406.14066, id 171) Controller...")

    # 1. Default-off check
    off_ctrl = TurboSpecController()
    assert off_ctrl.adjust_gamma(4, 0.9, 4) is None

    # 2. Enabled: high acceptance + low batch -> gamma increases
    ctrl = TurboSpecController(TurboSpecConfig(enabled=True, min_gamma=1, max_gamma=8, target_acceptance=0.7))
    assert ctrl.adjust_gamma(4, observed_acceptance=0.85, batch_size=4, max_batch_size=32) == 5

    # 3. Low acceptance or high batch -> gamma decreases
    assert ctrl.adjust_gamma(4, observed_acceptance=0.30, batch_size=4, max_batch_size=32) == 3
    assert ctrl.adjust_gamma(4, observed_acceptance=0.85, batch_size=30, max_batch_size=32) == 3

    print("[PASS] TurboSpec (arXiv:2406.14066, id 171) passed!")


if __name__ == "__main__":
    main()
