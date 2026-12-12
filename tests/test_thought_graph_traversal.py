# Thought Graph Traversal (arXiv:2506.11989, manifest id 159, Bucket 7):
# Proving test for the core mechanism adapted to the serving batcher.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import *

import nexus_llm.continuous_batcher as cb


def main():
    print("[Test] Thought Graph Traversal (arXiv:2506.11989, id 159)...")

    off = cb.ThoughtGraphTraverser()
    assert off.traverse({}, {}, "r", 3) is None
    on = cb.ThoughtGraphTraverser(cb.ThoughtGraphConfig(enabled=True))
    ch = {"r": ["a", "b"], "a": ["c"], "b": [], "c": []}
    sc = {"r": 0.0, "a": 0.9, "b": 0.1, "c": 1.0}
    assert on.traverse(ch, sc, "r", 3) == ["r", "a", "c"]
    assert len(on.traverse(ch, sc, "r", 2)) == 2

    print("[PASS] Thought Graph Traversal (arXiv:2506.11989, id 159) passed!")


if __name__ == "__main__":
    main()
