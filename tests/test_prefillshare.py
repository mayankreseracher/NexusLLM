# PrefillShare (arXiv:2602.12029, manifest id 128, Bucket 5):
# Proving test for shared prefill KV reuse across multi-LLM disaggregated serving (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import PrefillShareConfig, PrefillShareRegistry


def main():
    print("[Test] PrefillShare (arXiv:2602.12029, id 128) Registry...")

    # 1. Default-off check
    off_reg = PrefillShareRegistry()
    assert not off_reg.register_prefill("ctx_abc", "qwen3", {"kv_ptr": 1})
    assert off_reg.lookup_shared_prefill("ctx_abc", "qwen3") is None

    # 2. Enabled: hit on same (context_hash, model_family), miss on different context
    reg = PrefillShareRegistry(PrefillShareConfig(enabled=True))
    assert reg.register_prefill("ctx_abc", "qwen3", {"kv_ptr": 42})
    assert reg.lookup_shared_prefill("ctx_abc", "qwen3") == {"kv_ptr": 42}
    assert reg.lookup_shared_prefill("ctx_xyz", "qwen3") is None

    print("[PASS] PrefillShare (arXiv:2602.12029, id 128) passed!")


if __name__ == "__main__":
    main()
