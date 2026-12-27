import unittest
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
python_dir = repo_root / "python"
for p in [str(python_dir), str(repo_root), str(repo_root.parent)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from nexus_llm.continuous_batcher import ContinuousBatchEngine
    from nexus_llm.prefix_cache import RadixPrefixCache
except ImportError:
    from nexus_engine.python.nexus_llm.continuous_batcher import ContinuousBatchEngine
    from nexus_engine.python.nexus_llm.prefix_cache import RadixPrefixCache

class TestContinuousBatch(unittest.TestCase):
    def setUp(self):
        self.p_cache = RadixPrefixCache()
        self.batcher = ContinuousBatchEngine(prefix_cache=self.p_cache, speculative_draft_len=3)

    def test_continuous_scheduling_lifecycle(self):
        prompt = [101, 102, 103, 104]
        req_id = self.batcher.add_request(prompt, max_new_tokens=10)

        # First step triggers prefill
        step_out = self.batcher.step()
        self.assertIn(req_id, step_out)

        # Subsequent steps generate speculative tokens until finished
        steps = 0
        while req_id not in self.batcher.finished_requests and steps < 20:
            self.batcher.step()
            steps += 1

        self.assertIn(req_id, self.batcher.finished_requests)
        fin = self.batcher.finished_requests[req_id]
        self.assertGreaterEqual(len(fin.generated_tokens), 10)

        # Verify speculative speedup metrics
        stats = self.batcher.get_throughput_stats()
        self.assertGreater(stats["speculative_speedup_factor"], 1.0)

class _FakeNativeEngine:
    """Minimal native engine exposing the owner-aware step API used by the
    batcher's native delegation path."""

    _engine_handle = object()

    def __init__(self):
        self.rid = None
        self.calls = 0

    def submit_request(self, rid, prompt, max_new):
        self.rid = rid

    def step_continuous_batch_ex(self, max_out=32):
        self.calls += 1
        if self.calls == 1:
            return 1, [99], [self.rid], [self.rid]
        return 0, [], [], []


class TestNativeBatcherFinish(unittest.TestCase):
    def test_native_finish_does_not_raise_and_records_request(self):
        native = _FakeNativeEngine()
        batcher = ContinuousBatchEngine(
            native_engine=native,
            vocab_size=100, target_dim=16, target_layers=1,
            draft_dim=8, draft_layers=1,
        )
        rid = batcher.add_request([1, 2, 3], max_new_tokens=2)
        first = batcher.step()
        self.assertIn(rid, first)
        self.assertEqual(first[rid], [99])
        batcher.step()
        self.assertIn(rid, batcher.finished_requests)
        self.assertEqual(batcher.finished_requests[rid].generated_tokens, [99])


if __name__ == "__main__":
    unittest.main()
