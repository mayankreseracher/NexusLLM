# LOIP Pipeline (arXiv:2512.21835, manifest id 115, Bucket 5):
# Proving test for the core mechanism adapted to the PD control plane.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import *

import nexus_llm.disaggregated_plane as dp


def main():
    print("[Test] LOIP Pipeline (arXiv:2512.21835, id 115)...")

    off = dp.LoipPipelinePlanner()
    assert off.pipeline_makespan(10.0, 10.0, 5) is None
    on = dp.LoipPipelinePlanner(dp.LoipConfig(enabled=True))
    r = on.pipeline_makespan(10.0, 10.0, 5)
    assert r["makespan_s"] < r["sequential_s"] and r["speedup"] > 1.0
    r1 = on.pipeline_makespan(10.0, 10.0, 1)
    assert abs(r1["makespan_s"] - 20.0) < 1e-9

    print("[PASS] LOIP Pipeline (arXiv:2512.21835, id 115) passed!")


if __name__ == "__main__":
    main()
