# FluidPD (arXiv:2610.06917, manifest id 123, Bucket 5):
# Proving test for in-place elasticity in SLO-aware PD disaggregated serving (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import FluidPDConfig, FluidPDElasticController


def main():
    print("[Test] FluidPD (arXiv:2610.06917, id 123) Elastic Controller...")

    # 1. Default-off check
    assert FluidPDElasticController().rebalance_roles(2, 6, 300.0, 20.0) is None

    # 2. Enabled: TTFT violation -> +1 prefill, -1 decode; TPOT violation -> -1 prefill, +1 decode
    ctrl = FluidPDElasticController(FluidPDConfig(enabled=True, ttft_slo_ms=200.0, tpot_slo_ms=50.0))
    assert ctrl.rebalance_roles(2, 6, observed_ttft_ms=250.0, observed_tpot_ms=20.0) == (3, 5)
    assert ctrl.rebalance_roles(4, 4, observed_ttft_ms=100.0, observed_tpot_ms=70.0) == (3, 5)

    print("[PASS] FluidPD (arXiv:2610.06917, id 123) passed!")


if __name__ == "__main__":
    main()
