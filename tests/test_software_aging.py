# Software Aging Rejuvenation (arXiv:2606.11916, manifest id 165, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] Software Aging Rejuvenation (arXiv:2606.11916, id 165)...")

    off = cb.SoftwareAgingMonitor()
    assert off.should_rejuvenate(10.0, 0.1) is None
    on = cb.SoftwareAgingMonitor(cb.SoftwareAgingConfig(enabled=True, slowdown_threshold=0.2))
    assert on.should_rejuvenate(1.0, 0.1) is False
    assert on.should_rejuvenate(3.0, 0.1) is True

    print("[PASS] Software Aging Rejuvenation (arXiv:2606.11916, id 165) passed!")


if __name__ == "__main__":
    main()
