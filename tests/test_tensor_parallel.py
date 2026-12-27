import sys
import unittest
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
python_dir = repo_root / "python"
for p in [str(python_dir), str(repo_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from nexus_llm import NexusNativeEngine


class TestTensorParallelPython(unittest.TestCase):
    def test_verify_tensor_parallel_self_check(self):
        eng = NexusNativeEngine(tier0_mb=16, tier1_mb=32, max_kv_blocks=64)
        try:
            self.assertEqual(eng.verify_tensor_parallel(2), 0)
            self.assertEqual(eng.verify_tensor_parallel(4), 0)
        finally:
            eng.close()

    def test_tp1_vs_tp2_tp4_python_parity(self):
        prompt = [12, 47, 105, 319]
        eng1 = NexusNativeEngine(tier0_mb=16, tier1_mb=32, max_kv_blocks=64, tp_size=1)
        eng2 = NexusNativeEngine(tier0_mb=16, tier1_mb=32, max_kv_blocks=64, tp_size=2)
        eng4 = NexusNativeEngine(tier0_mb=16, tier1_mb=32, max_kv_blocks=64, tp_size=4)
        try:
            tok1 = eng1.forward_sequence(prompt, temperature=0.0)
            tok2 = eng2.forward_sequence(prompt, temperature=0.0)
            tok4 = eng4.forward_sequence(prompt, temperature=0.0)
            self.assertEqual(tok1, tok2)
            self.assertEqual(tok1, tok4)

            st2 = eng2.get_tp_stats()
            st4 = eng4.get_tp_stats()
            self.assertTrue(st2.enabled)
            self.assertEqual(st2.tp_size, 2)
            self.assertEqual(st4.tp_size, 4)
            self.assertGreater(st2.weight_memory_reduction_ratio, 1.5)
            self.assertGreater(st4.weight_memory_reduction_ratio, 2.5)
            self.assertEqual(st2.total_allreduce_calls, 2 * 4 * len(prompt))
            self.assertEqual(st2.total_allgather_calls, len(prompt))

            # Continuous batching under TP=2
            self.assertTrue(eng2.submit_request("py_tp_req", prompt, max_new_tokens=3))
            count, toks = eng2.step_continuous_batch(max_out=4)
            self.assertEqual(count, 1)
            self.assertEqual(toks[0], tok1)
        finally:
            eng1.close()
            eng2.close()
            eng4.close()


if __name__ == "__main__":
    unittest.main()
