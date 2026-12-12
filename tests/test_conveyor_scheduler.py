# Conveyor (arXiv:2406.00059, manifest id 161, Bucket 7):
# Proving test for tool-aware LLM serving with early partial tool-call dispatch (Sec. 3).

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from nexus_llm.continuous_batcher import ConveyorConfig, ConveyorToolScheduler


def main():
    print("[Test] Conveyor (arXiv:2406.00059, id 161) Tool Scheduler...")

    stream_done = 'Thinking... <tool>{"fn":"search","q":"llm"}</tool> continuing...'
    stream_partial = 'Thinking... <tool>{"fn":"search"'

    # 1. Default-off check
    off_sched = ConveyorToolScheduler()
    assert off_sched.extract_ready_tool_call(stream_done) is None

    # 2. Enabled: complete tool call extracted early; incomplete returns None
    sched = ConveyorToolScheduler(ConveyorConfig(enabled=True))
    assert sched.extract_ready_tool_call(stream_partial) is None
    assert sched.extract_ready_tool_call(stream_done) == '{"fn":"search","q":"llm"}'

    print("[PASS] Conveyor (arXiv:2406.00059, id 161) passed!")


if __name__ == "__main__":
    main()
