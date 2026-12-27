import json
import struct
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from nexus_llm.model_management import ModelManagementConverter, MFLASHKV_PAGE_SIZE


def _make_minimal_gguf(path: Path) -> None:
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 2, 1)  # v3, 2 tensors, 1 kv
    k = b"general.architecture"
    v = b"qwen35moe"
    buf += struct.pack("<Q", len(k)) + k + struct.pack("<I", 8) + struct.pack("<Q", len(v)) + v
    for tname, shape in [(b"blk.0.attn_qkv.weight", (64, 64)), (b"blk.0.ffn_gate_exps.weight", (8, 64, 64))]:
        buf += struct.pack("<Q", len(tname)) + tname
        buf += struct.pack("<I", len(shape))
        for d in shape:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", 0)  # F32
        buf += struct.pack("<Q", 0)  # offset
    buf += b"\x00" * 128
    path.write_bytes(bytes(buf))


def _make_minimal_safetensors(path: Path) -> None:
    hdr = json.dumps({
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [1000, 64], "data_offsets": [0, 128000]},
        "model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [64, 64], "data_offsets": [128000, 136192]},
        "model.layers.0.mlp.experts.0.gate_proj.weight": {"dtype": "BF16", "shape": [64, 64], "data_offsets": [136192, 144384]},
    }).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 1024)


def test_model_management_converter_all_formats(tmp_path):
    conv = ModelManagementConverter()

    # 1. GGUF -> .management
    gguf_p = tmp_path / "sample.gguf"
    _make_minimal_gguf(gguf_p)
    out_gguf = conv.convert(gguf_p)
    data_g = json.loads(out_gguf.read_text(encoding="utf-8"))
    assert data_g["source_format"] == "gguf"
    assert data_g["total_tensors"] == 2
    assert data_g["page_alignment_bytes"] == MFLASHKV_PAGE_SIZE
    assert data_g["tier1_host_dma_bytes"] > 0

    # 2. model.safetensors + nested text_config (Qwen4 MoE style) -> .management
    hf_dir = tmp_path / "qwen4_dir"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "vocab_size": 1000,
            "hidden_size": 64,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 40,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_experts": 256,
            "num_experts_per_tok": 8,
        },
    }), encoding="utf-8")
    _make_minimal_safetensors(hf_dir / "model-00001-of-00004.safetensors")
    out_hf = conv.convert(hf_dir)
    data_hf = json.loads(out_hf.read_text(encoding="utf-8"))
    assert data_hf["architecture"] == "qwen4_moe"
    assert data_hf["architecture_family"] == "qwen"
    assert data_hf["is_moe"] is True
    assert data_hf["num_experts"] == 256
    assert data_hf["shard_audit"]["complete"] is False
    assert data_hf["shard_audit"]["present_shards"] == 1
    assert data_hf["shard_audit"]["expected_shards"] == 4

    # 3. PyTorch .pt and ONNX .onnx
    pt_p = tmp_path / "model.pt"
    pt_p.write_bytes(b"PT_MOCK")
    onnx_p = tmp_path / "model.onnx"
    onnx_p.write_bytes(b"ONNX_MOCK")
    assert json.loads(conv.convert(pt_p).read_text())["source_format"] == "pytorch_bin"
    assert json.loads(conv.convert(onnx_p).read_text())["source_format"] == "onnx"
