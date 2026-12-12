# NetKV (arXiv:2606.03910, manifest id 139, Bucket 5):
# Proving test for network-aware decode instance selection (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.disaggregated_plane import NetKVConfig, NetKVInstanceSelector


def main():
    print("[Test] NetKV (arXiv:2606.03910, id 139) Instance Selector...")

    instances = [
        {"bandwidth_bps": 10e9, "rtt_ms": 1.0, "queue_ms": 50.0},   # congested queue
        {"bandwidth_bps": 100e9, "rtt_ms": 0.5, "queue_ms": 2.0},   # fast + low queue
    ]
    kv_bytes = 64 * 1024 * 1024  # 64 MB

    # 1. Default-off check
    assert NetKVInstanceSelector().select_decode_instance(kv_bytes, instances) is None

    # 2. Enabled: selects instance 1
    sel = NetKVInstanceSelector(NetKVConfig(enabled=True))
    assert sel.select_decode_instance(kv_bytes, instances) == 1

    print("[PASS] NetKV (arXiv:2606.03910, id 139) passed!")


if __name__ == "__main__":
    main()
