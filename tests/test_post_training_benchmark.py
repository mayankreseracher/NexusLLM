import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
python_dir = repo_root / "python"
for p in [str(python_dir), str(repo_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from nexus_llm import NexusTokenizer, UniversalModelLoader, DynamicMemoryTierManager
from nexus_llm.benchmark import run_post_training_benchmark


def _f32_to_bf16_u16(val: float) -> int:
    packed = struct.pack("<f", val)
    bits = struct.unpack("<I", packed)[0]
    rounding = 0x7FFF + ((bits >> 16) & 1)
    return (bits + rounding) >> 16


def _write_bf16_safetensors(path: Path, tensors):
    header = {}
    payload = bytearray()
    offset = 0
    for name, shape, floats in tensors:
        u16s = [_f32_to_bf16_u16(v) for v in floats]
        raw = struct.pack(f"<{len(u16s)}H", *u16s)
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload.extend(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(payload)


def _create_bf16_hf_dir(
    out_dir: Path,
    vocab: int = 32,
    hidden: int = 64,
    inter: int = 128,
    layers: int = 2,
    heads: int = 4,
    kv_heads: int = 2,
    lm_head_bias_token: int = -1,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # WordLevel + added special tokens tokenizer for clean deterministic token mapping
    tok_vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    words = [
        "hello", "world", "nexus", "post", "training", "benchmark", "eval", "pass",
        "alpha", "beta", "gamma", "delta", "model", "good", "fast", "test",
        "json", "status", "ok", "code", "token", "layer", "loss", "score",
        " ", ",", ".", ":", "\n",
    ]
    for w in words:
        if len(tok_vocab) < vocab:
            tok_vocab[w] = len(tok_vocab)
    while len(tok_vocab) < vocab:
        tok_vocab[f"tok{len(tok_vocab)}"] = len(tok_vocab)

    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": True},
            {"id": 1, "content": "<s>", "special": True},
            {"id": 2, "content": "</s>", "special": True},
        ],
        "model": {
            "type": "WordLevel",
            "vocab": tok_vocab,
        },
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2), encoding="utf-8")

    def det_floats(n: int, seed: int, scale: float):
        out = []
        s = seed
        for _ in range(n):
            s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
            u = ((s >> 8) & 0xFFFF) / 32768.0 - 1.0
            out.append(u * scale)
        return out

    # Give token embeddings non-zero distinct vectors + align target row in trained lm_head!
    emb = [0.15 if (c == 0) else (((r * 7 + c * 3) % 11) - 5) * 0.02 for r in range(vocab) for c in range(hidden)]
    head_dim = hidden // heads
    kv_dim = kv_heads * head_dim

    shard1 = [("model.embed_tokens.weight", [vocab, hidden], emb)]
    shard2 = []
    for l in range(layers):
        p = f"model.layers.{l}."
        dst = shard1 if l == 0 else shard2
        dst.append((p + "input_layernorm.weight", [hidden], [1.0] * hidden))
        dst.append((p + "self_attn.q_proj.weight", [hidden, hidden], det_floats(hidden * hidden, 100 + l, 0.04)))
        dst.append((p + "self_attn.k_proj.weight", [kv_dim, hidden], det_floats(kv_dim * hidden, 200 + l, 0.04)))
        dst.append((p + "self_attn.v_proj.weight", [kv_dim, hidden], det_floats(kv_dim * hidden, 300 + l, 0.04)))
        dst.append((p + "self_attn.o_proj.weight", [hidden, hidden], det_floats(hidden * hidden, 400 + l, 0.04)))
        dst.append((p + "post_attention_layernorm.weight", [hidden], [1.0] * hidden))
        dst.append((p + "mlp.gate_proj.weight", [inter, hidden], det_floats(inter * hidden, 500 + l, 0.04)))
        dst.append((p + "mlp.up_proj.weight", [inter, hidden], det_floats(inter * hidden, 600 + l, 0.04)))
        dst.append((p + "mlp.down_proj.weight", [hidden, inter], det_floats(hidden * inter, 700 + l, 0.04)))

    lm_head = [0.0] * (vocab * hidden)
    if lm_head_bias_token >= 0:
        # Boost cosine alignment with the positive-first-dim residual output so trained checkpoint prefers the target token!
        for r in range(vocab):
            for c in range(hidden):
                if r == lm_head_bias_token:
                    lm_head[r * hidden + c] = 0.8 if c == 0 else 0.05
                else:
                    lm_head[r * hidden + c] = -0.2 if c == 0 else 0.01
    else:
        lm_head = det_floats(vocab * hidden, 999, 0.05)

    shard2.append(("model.norm.weight", [hidden], [1.0] * hidden))
    shard2.append(("lm_head.weight", [vocab, hidden], lm_head))

    _write_bf16_safetensors(out_dir / "model-00001-of-00002.safetensors", shard1)
    _write_bf16_safetensors(out_dir / "model-00002-of-00002.safetensors", shard2)

    weight_map = {}
    for n, _, _ in shard1:
        weight_map[n] = "model-00001-of-00002.safetensors"
    for n, _, _ in shard2:
        weight_map[n] = "model-00002-of-00002.safetensors"
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1000}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )


class TestPostTrainingBenchmark(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="nexus_pt_bench_"))
        self.base_ckpt = self.tmp_dir / "base_ckpt"
        self.trained_ckpt = self.tmp_dir / "trained_ckpt"
        _create_bf16_hf_dir(self.base_ckpt, lm_head_bias_token=-1)
        # "pass" is vocab id 10 in tok_vocab above
        _create_bf16_hf_dir(self.trained_ckpt, lm_head_bias_token=10)

        self.eval_jsonl = self.tmp_dir / "eval.jsonl"
        self.eval_jsonl.write_text(
            json.dumps({"text": "pass pass pass pass pass pass pass pass"}) + "\n",
            encoding="utf-8",
        )

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_tokenizer_and_sharded_loader(self):
        tok = NexusTokenizer.from_path(str(self.trained_ckpt))
        ids = tok.encode("hello nexus pass", add_bos=True)
        self.assertEqual(ids[0], 1)
        self.assertGreaterEqual(len(ids), 4)
        self.assertIn("pass", tok.decode(ids))

        mem = DynamicMemoryTierManager(tier0_capacity_mb=64, tier1_capacity_mb=256)
        try:
            loader = UniversalModelLoader(memory_tier_manager=mem)
            self.assertTrue(loader.load(str(self.trained_ckpt)))
            self.assertEqual(loader.detected_format, "safetensors_sharded")
            self.assertEqual(loader.metadata["hidden_size"], 64)
            self.assertEqual(loader.metadata["num_key_value_heads"], 2)
            self.assertIn("lm_head.weight", loader.tensors)
            self.assertIn("model.embed_tokens.weight", loader.tensors)
        finally:
            mem.close()

    def test_post_training_benchmark_baseline_delta_tp_and_reports(self):
        out_json = self.tmp_dir / "report.json"
        out_md = self.tmp_dir / "report.md"

        report = run_post_training_benchmark(
            model_path=str(self.trained_ckpt),
            baseline_path=str(self.base_ckpt),
            eval_jsonl_path=str(self.eval_jsonl),
            prompts=["hello nexus pass", "benchmark eval status ok"],
            tp_size=1,
            tp_sweep=[1, 2],
            concurrency=2,
            gen_len=4,
            tier0_mb=32,
            tier1_mb=128,
            max_kv_blocks=128,
            output_json=str(out_json),
            output_markdown=str(out_md),
            quiet=True,
        )

        self.assertEqual(report["model"]["architecture"], "llama")
        self.assertEqual(report["model"]["vocab_size"], 32)
        self.assertEqual(report["model"]["loaded_tensors"], 21)
        self.assertGreater(report["quality"]["total_tokens_evaluated"], 0)
        self.assertGreater(report["quality"]["perplexity"], 0.0)
        self.assertEqual(report["serving_latency"]["valid_utf8_rate_pct"], 100.0)

        # Trained checkpoint must show lower perplexity & lower NLL than noisy baseline
        cmp_data = report["baseline_comparison"]
        self.assertIsNotNone(cmp_data)
        self.assertLess(cmp_data["perplexity_delta"], 0.0)
        self.assertLess(cmp_data["nll_delta"], 0.0)

        # TP=1 vs TP=2 parity & memory reduction verified on loaded BF16 checkpoint
        tp_rows = report["tp_scaling"]
        self.assertEqual(len(tp_rows), 2)
        self.assertTrue(all(r["parity_matches_tp1"] for r in tp_rows))
        self.assertGreater(tp_rows[1]["weight_memory_reduction_ratio"], 1.3)

        self.assertTrue(out_json.exists() and out_md.exists())
        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(parsed["quality"]["perplexity"], report["quality"]["perplexity"])
        self.assertIn("NexusLLM Post-Training Benchmark Report", out_md.read_text(encoding="utf-8"))

        # Verify CLI invocation via python -m nexus_llm.benchmark
        cli_json = self.tmp_dir / "cli_report.json"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(python_dir)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "nexus_llm.benchmark",
                "--model",
                str(self.trained_ckpt),
                "--eval-jsonl",
                str(self.eval_jsonl),
                "--concurrency",
                "2",
                "--gen-len",
                "4",
                "--output",
                str(cli_json),
            ],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertTrue(cli_json.exists())


if __name__ == "__main__":
    unittest.main()
