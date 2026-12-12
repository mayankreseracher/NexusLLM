# DualScale (arXiv:2602.18755, manifest id 140, Bucket 5):
# Proving test for phase-aware DVFS frequency scaling (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import DualScaleConfig, DualScaleDVFSController


def main():
    print("[Test] DualScale (arXiv:2602.18755, id 140) DVFS Controller...")

    # 1. Default-off check
    assert DualScaleDVFSController().target_freq_mhz("DECODE", 0.3) is None

    # 2. Enabled: PREFILL -> 1410 MHz, DECODE with slack -> 900 MHz
    ctrl = DualScaleDVFSController(DualScaleConfig(enabled=True, prefill_freq_mhz=1410, decode_freq_mhz=900))
    assert ctrl.target_freq_mhz("PREFILL", 0.3) == 1410
    assert ctrl.target_freq_mhz("DECODE", 0.3) == 900

    print("[PASS] DualScale (arXiv:2602.18755, id 140) passed!")


if __name__ == "__main__":
    main()
