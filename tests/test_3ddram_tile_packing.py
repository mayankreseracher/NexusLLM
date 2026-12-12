# 3D-DRAM Tile Packing (arXiv:2603.04797, manifest id 176, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] 3D-DRAM Tile Packing (arXiv:2603.04797, id 176)...")

    off = cb.Dram3dTilePacker()
    assert off.pack_stacks([10], 100) is None
    on = cb.Dram3dTilePacker(cb.Dram3dConfig(enabled=True))
    stacks = on.pack_stacks([60, 50, 40, 30], 100)
    assert len(stacks) == 2 and sorted(i for s in stacks for i in s) == [0, 1, 2, 3]

    print("[PASS] 3D-DRAM Tile Packing (arXiv:2603.04797, id 176) passed!")


if __name__ == "__main__":
    main()
