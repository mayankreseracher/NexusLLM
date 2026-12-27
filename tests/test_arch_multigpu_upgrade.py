import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from nexus_llm.bindings import NexusNativeEngine
from nexus_llm.universal_loader import UniversalModelLoader


def test_multigpu_cuda_abi_probe():
    eng = NexusNativeEngine(tier0_mb=16, tier1_mb=32, max_kv_blocks=64)
    cnt = eng.get_cuda_device_count()
    assert isinstance(cnt, int) and cnt >= 0
    assert eng.can_devices_access_peer(0, 0) is True
    active_papers = eng.configure_research_suite(True)
    assert active_papers >= 145
    assert eng.get_total_wired_paper_count() >= 210
    hs = eng.get_hybrid_stats()
    assert hasattr(hs, "predictive_prefetches") and hasattr(hs, "elastic_expansions")
    assert hasattr(hs, "pinned_dma_active") and hasattr(hs, "dual_stream_overlap_active")


def test_universal_loader_kimi_glm_minimax(tmp_path):
    for arch, fam, extra in [
        ("kimi_k3", "kimi", {"kv_lora_rank": 512, "n_routed_experts": 384, "num_experts_per_tok": 8}),
        ("glm4_moe", "glm", {"partial_rotary_factor": 0.5, "num_local_experts": 128, "num_experts_per_tok": 8}),
        ("minimax_m1", "minimax", {"num_local_experts": 32, "num_experts_per_tok": 2}),
    ]:
        d = tmp_path / arch
        d.mkdir()
        cfg = {
            "model_type": arch,
            "vocab_size": 131072,
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            **extra,
        }
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        loader = UniversalModelLoader()
        assert loader._load_hf_config(str(d / "config.json")) is True
        assert loader.metadata["architecture_family"] == fam
        assert loader.metadata["is_moe"] is True
        if arch == "kimi_k3":
            assert loader.metadata["is_mla"] is True
            assert loader.metadata["kv_lora_rank"] == 512
