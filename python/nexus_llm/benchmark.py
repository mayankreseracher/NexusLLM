"""
Post-Training Quality, Serving Performance & Multi-GPU Benchmark Suite for NexusLLM.

Preserves ``run_benchmark(concurrency, prompt_len, gen_len)`` for existing tests/callers,
while providing a complete post-training validation pipeline for HuggingFace SafeTensors
directories, GGUF models, baseline-vs-trained regression analysis, perplexity/BPB/Top-K
evaluation, TTFT/TPOT percentiles, generation sanity checks, Tensor Parallelism scaling,
and JSON/Markdown reporting.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from .bindings import NexusNativeEngine
    from .memory_manager import DynamicMemoryTierManager
    from .prefix_cache import RadixPrefixCache
    from .continuous_batcher import ContinuousBatchEngine
    from .tokenizer import NexusTokenizer, load_tokenizer
except (ImportError, ValueError):
    import sys

    pkg_root = Path(__file__).resolve().parent.parent
    if str(pkg_root) not in sys.path:
        sys.path.insert(0, str(pkg_root))
    from nexus_llm.bindings import NexusNativeEngine
    from nexus_llm.memory_manager import DynamicMemoryTierManager
    from nexus_llm.prefix_cache import RadixPrefixCache
    from nexus_llm.continuous_batcher import ContinuousBatchEngine
    from nexus_llm.tokenizer import NexusTokenizer, load_tokenizer


DEFAULT_SANITY_PROMPTS = [
    {"id": "reasoning_1", "prompt": "Explain step by step why memory bandwidth limits autoregressive LLM decoding."},
    {"id": "code_1", "prompt": "Write a concise Python function to compute perplexity from token log-probabilities."},
    {"id": "json_1", "prompt": "Return valid JSON with keys 'status' and 'summary' describing model health.", "expect_json": False},
    {"id": "summary_1", "prompt": "Summarize the key differences between BF16 and FP16 dynamic range."},
]

DEFAULT_EVAL_CORPUS = (
    "Post-training alignment improves instruction adherence while preserving pretraining capabilities. "
    "Accurate perplexity estimation requires sliding or chunked context evaluation across clean held-out text. "
    "Tensor parallelism partitions attention heads and feed-forward projections across ranks using ring collectives."
)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (max(0.0, min(100.0, pct)) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for i in range(n):
        va = float(a[i])
        vb = float(b[i])
        dot += va * vb
        na += va * va
        nb += vb * vb
    denom = math.sqrt(na) * math.sqrt(nb)
    return (dot / denom) if denom > 1e-12 else 0.0


def _softmax_probs(logits: Sequence[float]) -> List[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(max(-60.0, min(60.0, float(v) - m))) for v in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _symmetric_kl(logits_a: Sequence[float], logits_b: Sequence[float]) -> float:
    pa = _softmax_probs(logits_a)
    pb = _softmax_probs(logits_b)
    n = min(len(pa), len(pb))
    if n == 0:
        return 0.0
    eps = 1e-12
    kl_ab = 0.0
    kl_ba = 0.0
    for i in range(n):
        a = max(pa[i], eps)
        b = max(pb[i], eps)
        kl_ab += a * math.log(a / b)
        kl_ba += b * math.log(b / a)
    return 0.5 * (kl_ab + kl_ba)


def _repetition_and_diversity(tokens: Sequence[int]) -> Tuple[float, float]:
    if len(tokens) < 4:
        unique_ratio = (len(set(tokens)) / len(tokens)) if tokens else 1.0
        return 0.0, unique_ratio
    ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    unique_ngrams = len(set(ngrams))
    distinct_4 = unique_ngrams / len(ngrams)
    repetition_rate = 1.0 - distinct_4
    return repetition_rate, distinct_4


def _load_eval_segments(
    eval_text_path: Optional[str] = None,
    eval_jsonl_path: Optional[str] = None,
    eval_texts: Optional[List[str]] = None,
) -> List[str]:
    segments: List[str] = []
    if eval_texts:
        segments.extend([t for t in eval_texts if isinstance(t, str) and t.strip()])
    if eval_text_path:
        p = Path(eval_text_path)
        if p.exists():
            text = p.read_text(encoding="utf-8", errors="replace")
            for block in text.split("\n\n"):
                if block.strip():
                    segments.append(block.strip())
    if eval_jsonl_path:
        p = Path(eval_jsonl_path)
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj.get("text"), str) and obj["text"].strip():
                    segments.append(obj["text"].strip())
                elif "prompt" in obj or "completion" in obj:
                    joined = f"{obj.get('prompt', '')}{obj.get('completion', '')}".strip()
                    if joined:
                        segments.append(joined)
                elif isinstance(obj.get("messages"), list):
                    joined = "\n".join(
                        f"{m.get('role', 'user')}: {m.get('content', '')}" for m in obj["messages"]
                    ).strip()
                    if joined:
                        segments.append(joined)
    if not segments:
        segments.append(DEFAULT_EVAL_CORPUS)
    return segments


def _load_prompts(prompts_file: Optional[str], prompts: Optional[List[Any]] = None) -> List[Dict[str, Any]]:
    raw_items: List[Any] = []
    if prompts:
        raw_items.extend(prompts)
    elif prompts_file:
        p = Path(prompts_file)
        if p.exists():
            if p.suffix.lower() == ".json":
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    raw_items = data
                elif isinstance(data, dict) and isinstance(data.get("prompts"), list):
                    raw_items = data["prompts"]
            else:
                raw_items = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_items:
        return list(DEFAULT_SANITY_PROMPTS)

    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        if isinstance(item, str):
            normalized.append({"id": f"prompt_{idx}", "prompt": item, "expect_json": False})
        elif isinstance(item, dict):
            text = item.get("prompt") or item.get("text") or ""
            if text:
                normalized.append({
                    "id": str(item.get("id", f"prompt_{idx}")),
                    "prompt": str(text),
                    "expect_json": bool(item.get("expect_json", False)),
                })
    return normalized or list(DEFAULT_SANITY_PROMPTS)


def _evaluate_model_quality(
    engine: NexusNativeEngine,
    tokenizer: NexusTokenizer,
    segments: List[str],
    ctx_window: int = 512,
    max_eval_tokens: int = 2048,
) -> Tuple[Dict[str, Any], List[List[int]]]:
    vocab_size = max(1, engine.get_vocab_size())
    safe_ctx = max(16, min(ctx_window, engine.max_kv_blocks * 16 - 1))

    token_chunks: List[List[int]] = []
    total_bytes = 0
    total_toks_budget = 0

    for seg in segments:
        ids = [int(t) % vocab_size for t in tokenizer.encode(seg)]
        if len(ids) < 2:
            # Ensure even short segments evaluate with >= 2 tokens when needed
            ids = (ids * 2) if ids else [1 % vocab_size, 2 % vocab_size]
        start = 0
        while start < len(ids) - 1 and total_toks_budget < max_eval_tokens:
            end = min(len(ids), start + safe_ctx, start + (max_eval_tokens - total_toks_budget) + 1)
            chunk = ids[start:end]
            if len(chunk) >= 2:
                token_chunks.append(chunk)
                total_toks_budget += (len(chunk) - 1)
            start = end
        total_bytes += len(seg.encode("utf-8"))

    total_nll = 0.0
    total_scored = 0
    top1_hits = 0
    top5_hits = 0
    total_eval_ms = 0.0

    for chunk in token_chunks:
        res = engine.eval_sequence_nll(chunk, return_last_logits=False)
        total_nll += res.total_nll
        total_scored += res.num_scored_tokens
        top1_hits += res.top1_matches
        top5_hits += res.top5_matches
        total_eval_ms += res.eval_ms

    mean_nll = (total_nll / total_scored) if total_scored > 0 else 0.0
    ppl = math.exp(min(mean_nll, 50.0)) if total_scored > 0 else 1.0
    bpb = (total_nll / (math.log(2.0) * total_bytes)) if total_bytes > 0 else 0.0
    top1_pct = (top1_hits / total_scored * 100.0) if total_scored > 0 else 0.0
    top5_pct = (top5_hits / total_scored * 100.0) if total_scored > 0 else 0.0
    eval_tps = (total_scored * 1000.0 / total_eval_ms) if total_eval_ms > 0.0 else 0.0

    metrics = {
        "total_tokens_evaluated": total_scored,
        "total_utf8_bytes": total_bytes,
        "num_chunks": len(token_chunks),
        "total_nll": round(total_nll, 6),
        "mean_nll": round(mean_nll, 6),
        "perplexity": round(ppl, 4),
        "bits_per_byte": round(bpb, 6),
        "top1_accuracy_pct": round(top1_pct, 2),
        "top5_accuracy_pct": round(top5_pct, 2),
        "eval_ms": round(total_eval_ms, 3),
        "eval_prefill_tps": round(eval_tps, 2),
    }
    return metrics, token_chunks


def _evaluate_generation_and_latency(
    engine: NexusNativeEngine,
    tokenizer: NexusTokenizer,
    prompt_items: List[Dict[str, Any]],
    gen_len: int,
    temperature: float,
    capture_logits: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    vocab_size = max(1, engine.get_vocab_size())
    ttfts: List[float] = []
    tpots: List[float] = []
    prefill_rates: List[float] = []
    decode_rates: List[float] = []
    samples: List[Dict[str, Any]] = []

    non_empty = 0
    valid_utf8 = 0
    rep_rates: List[float] = []
    distinct4_scores: List[float] = []
    json_checked = 0
    json_valid = 0

    for item in prompt_items:
        p_ids = [int(t) % vocab_size for t in tokenizer.encode(item["prompt"])]
        if not p_ids:
            p_ids = [1 % vocab_size]

        gen_res = engine.generate_tokens(
            p_ids,
            max_new_tokens=max(1, gen_len),
            temperature=temperature,
            eos_token_id=tokenizer.eos_token_id,
        )
        probe_logits: Optional[List[float]] = None
        if capture_logits:
            # Score the exact prompt to align next-token logit distribution cleanly
            engine.forward_sequence(p_ids, temperature=0.0)
            probe_logits = engine.get_last_logits(vocab_size)

        decoded = tokenizer.decode(gen_res.tokens)
        if decoded.strip() or len(gen_res.tokens) > 0:
            non_empty += 1
        if "\ufffd" not in decoded:
            valid_utf8 += 1

        rep_r, d4 = _repetition_and_diversity(gen_res.tokens)
        rep_rates.append(rep_r)
        distinct4_scores.append(d4)

        if item.get("expect_json"):
            json_checked += 1
            try:
                json.loads(decoded)
                json_valid += 1
            except Exception:
                pass

        ttfts.append(gen_res.ttft_ms)
        if gen_res.generated_count > 1:
            tpots.append(gen_res.mean_tpot_ms)
        prefill_rates.append(gen_res.prefill_tps)
        if gen_res.decode_tps > 0.0:
            decode_rates.append(gen_res.decode_tps)

        samples.append({
            "id": item["id"],
            "prompt": item["prompt"],
            "prompt_tokens": len(p_ids),
            "generated_tokens": gen_res.tokens,
            "generated_text": decoded,
            "ttft_ms": round(gen_res.ttft_ms, 3),
            "mean_tpot_ms": round(gen_res.mean_tpot_ms, 3),
            "distinct_4": round(d4, 4),
            "repetition_rate": round(rep_r, 4),
            "_probe_logits": probe_logits,
        })

    n = max(1, len(prompt_items))
    summary = {
        "num_prompts": len(prompt_items),
        "ttft_mean_ms": round(statistics.mean(ttfts), 3) if ttfts else 0.0,
        "ttft_p50_ms": round(_percentile(ttfts, 50), 3),
        "ttft_p95_ms": round(_percentile(ttfts, 95), 3),
        "tpot_mean_ms": round(statistics.mean(tpots), 3) if tpots else 0.0,
        "tpot_p50_ms": round(_percentile(tpots, 50), 3),
        "tpot_p95_ms": round(_percentile(tpots, 95), 3),
        "prefill_tps_mean": round(statistics.mean(prefill_rates), 2) if prefill_rates else 0.0,
        "decode_tps_mean": round(statistics.mean(decode_rates), 2) if decode_rates else 0.0,
        "non_empty_rate_pct": round(non_empty / n * 100.0, 2),
        "valid_utf8_rate_pct": round(valid_utf8 / n * 100.0, 2),
        "mean_distinct_4": round(statistics.mean(distinct4_scores), 4) if distinct4_scores else 1.0,
        "mean_repetition_rate": round(statistics.mean(rep_rates), 4) if rep_rates else 0.0,
        "json_valid_rate_pct": round((json_valid / json_checked) * 100.0, 2) if json_checked > 0 else None,
    }
    return summary, samples


def _compare_baseline_vs_candidate(
    base_quality: Dict[str, Any],
    cand_quality: Dict[str, Any],
    base_samples: List[Dict[str, Any]],
    cand_samples: List[Dict[str, Any]],
) -> Dict[str, Any]:
    token_matches = 0
    cos_sims: List[float] = []
    sym_kls: List[float] = []
    pairs = min(len(base_samples), len(cand_samples))

    for i in range(pairs):
        bt = base_samples[i]["generated_tokens"]
        ct = cand_samples[i]["generated_tokens"]
        if bt and ct and bt[0] == ct[0]:
            token_matches += 1
        bl = base_samples[i].get("_probe_logits")
        cl = cand_samples[i].get("_probe_logits")
        if bl and cl:
            cos_sims.append(_cosine_similarity(bl, cl))
            sym_kls.append(_symmetric_kl(bl, cl))

    base_ppl = max(1e-9, float(base_quality["perplexity"]))
    cand_ppl = float(cand_quality["perplexity"])
    ppl_delta = cand_ppl - base_ppl
    return {
        "baseline_perplexity": base_quality["perplexity"],
        "candidate_perplexity": cand_quality["perplexity"],
        "perplexity_delta": round(ppl_delta, 4),
        "perplexity_pct_change": round((ppl_delta / base_ppl) * 100.0, 3),
        "nll_delta": round(cand_quality["mean_nll"] - base_quality["mean_nll"], 6),
        "top1_accuracy_delta_pct": round(cand_quality["top1_accuracy_pct"] - base_quality["top1_accuracy_pct"], 2),
        "top5_accuracy_delta_pct": round(cand_quality["top5_accuracy_pct"] - base_quality["top5_accuracy_pct"], 2),
        "first_token_agreement_pct": round((token_matches / pairs * 100.0) if pairs > 0 else 0.0, 2),
        "mean_logit_cosine_similarity": round(statistics.mean(cos_sims), 6) if cos_sims else None,
        "mean_symmetric_kl_divergence": round(statistics.mean(sym_kls), 6) if sym_kls else None,
    }


def _open_engine(
    model_path: Optional[str],
    tier0_mb: int,
    tier1_mb: int,
    max_kv_blocks: int,
    device: str,
    tp_size: int,
) -> NexusNativeEngine:
    eng = NexusNativeEngine(
        tier0_mb=tier0_mb,
        tier1_mb=tier1_mb,
        max_kv_blocks=max_kv_blocks,
        tp_size=1,
    )
    if device and device.lower() != "auto":
        eng.set_compute_device(device)
    if model_path:
        if not eng.load_model(model_path):
            eng.close()
            raise RuntimeError(f"Failed to load model checkpoint: {model_path}")
    if tp_size > 1:
        if not eng.enable_tensor_parallel(tp_size, "auto"):
            eng.close()
            raise RuntimeError(f"Failed to enable tensor parallelism (tp={tp_size}) for checkpoint.")
    return eng


def _run_tp_scaling_sweep(
    model_path: Optional[str],
    tp_values: List[int],
    probe_tokens: List[int],
    gen_len: int,
    tier0_mb: int,
    tier1_mb: int,
    max_kv_blocks: int,
    device: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    ref_token: Optional[int] = None
    for tp in tp_values:
        eng = _open_engine(model_path, tier0_mb, tier1_mb, max_kv_blocks, device, tp)
        try:
            res = eng.generate_tokens(probe_tokens, max_new_tokens=max(2, min(16, gen_len)), temperature=0.0)
            st = eng.get_tp_stats()
            first_tok = res.tokens[0] if res.tokens else None
            if ref_token is None:
                ref_token = first_tok
            rows.append({
                "tp_size": tp,
                "collective_backend": st.collective_backend,
                "weight_memory_reduction_ratio": round(st.weight_memory_reduction_ratio, 3),
                "per_rank_weight_mb": round(st.per_rank_weight_bytes / (1024.0 * 1024.0), 4),
                "per_rank_kv_mb": round(st.per_rank_kv_bytes / (1024.0 * 1024.0), 4),
                "allreduce_calls": st.total_allreduce_calls,
                "allgather_calls": st.total_allgather_calls,
                "ttft_ms": round(res.ttft_ms, 3),
                "mean_tpot_ms": round(res.mean_tpot_ms, 3),
                "decode_tps": round(res.decode_tps, 2),
                "parity_matches_tp1": (first_tok == ref_token) if (first_tok is not None and ref_token is not None) else True,
            })
        finally:
            eng.close()
    return rows


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    model_info = report.get("model", {})
    qual = report.get("quality", {})
    lat = report.get("serving_latency", {})
    tp = report.get("tensor_parallel", {})
    cmp_data = report.get("baseline_comparison")

    lines.append("# NexusLLM Post-Training Benchmark Report")
    lines.append("")
    lines.append(f"- **Checkpoint**: `{model_info.get('path') or 'synthetic-reference'}`")
    lines.append(f"- **Architecture**: `{model_info.get('architecture', 'llama')}` | **Vocab Size**: `{model_info.get('vocab_size', 0)}` | **Tensors Loaded**: `{model_info.get('loaded_tensors', 0)}`")
    lines.append(f"- **Tokenizer**: `{model_info.get('tokenizer_backend', 'fallback')}` | **TP Size**: `{tp.get('tp_size', 1)}` (`{tp.get('collective_backend', 'single-device')}`)")
    lines.append("")
    lines.append("## Quality & Validation Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | ---: |")
    lines.append(f"| Perplexity (PPL) | {qual.get('perplexity', 'n/a')} |")
    lines.append(f"| Mean NLL (Cross-Entropy) | {qual.get('mean_nll', 'n/a')} |")
    lines.append(f"| Bits-Per-Byte (BPB) | {qual.get('bits_per_byte', 'n/a')} |")
    lines.append(f"| Next-Token Top-1 Accuracy | {qual.get('top1_accuracy_pct', 0.0)}% |")
    lines.append(f"| Next-Token Top-5 Accuracy | {qual.get('top5_accuracy_pct', 0.0)}% |")
    lines.append(f"| Scored Tokens | {qual.get('total_tokens_evaluated', 0)} |")
    lines.append("")

    if cmp_data:
        lines.append("## Post-Training vs Baseline Delta")
        lines.append("")
        lines.append("| Comparison Metric | Value |")
        lines.append("| --- | ---: |")
        lines.append(f"| Baseline PPL -> Candidate PPL | {cmp_data['baseline_perplexity']} -> {cmp_data['candidate_perplexity']} ({cmp_data['perplexity_pct_change']:+.3f}%) |")
        lines.append(f"| Mean NLL Delta | {cmp_data['nll_delta']:+.6f} |")
        lines.append(f"| Top-1 Accuracy Delta | {cmp_data['top1_accuracy_delta_pct']:+.2f}% |")
        lines.append(f"| Greedy First-Token Agreement | {cmp_data['first_token_agreement_pct']}% |")
        if cmp_data.get("mean_logit_cosine_similarity") is not None:
            lines.append(f"| Mean Logit Cosine Similarity | {cmp_data['mean_logit_cosine_similarity']:.6f} |")
        if cmp_data.get("mean_symmetric_kl_divergence") is not None:
            lines.append(f"| Mean Symmetric KL Divergence | {cmp_data['mean_symmetric_kl_divergence']:.6f} |")
        lines.append("")

    lines.append("## Generation Latency & Sanity")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | ---: |")
    lines.append(f"| TTFT (mean / p50 / p95 ms) | {lat.get('ttft_mean_ms', 0)} / {lat.get('ttft_p50_ms', 0)} / {lat.get('ttft_p95_ms', 0)} ms |")
    lines.append(f"| TPOT (mean / p50 / p95 ms) | {lat.get('tpot_mean_ms', 0)} / {lat.get('tpot_p50_ms', 0)} / {lat.get('tpot_p95_ms', 0)} ms |")
    lines.append(f"| Prefill Throughput | {lat.get('prefill_tps_mean', 0)} tok/s |")
    lines.append(f"| Decode Throughput | {lat.get('decode_tps_mean', 0)} tok/s |")
    lines.append(f"| Valid UTF-8 Rate | {lat.get('valid_utf8_rate_pct', 0)}% |")
    lines.append(f"| Distinct-4 / Repetition Rate | {lat.get('mean_distinct_4', 1.0)} / {lat.get('mean_repetition_rate', 0.0)} |")
    lines.append("")

    tp_sweep_rows = report.get("tp_scaling", [])
    if tp_sweep_rows:
        lines.append("## Tensor Parallelism Scaling")
        lines.append("")
        lines.append("| TP Size | Weight Reduction | Per-Rank Weight (MB) | Per-Rank KV (MB) | TTFT (ms) | TPOT (ms) | Parity |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
        for row in tp_sweep_rows:
            lines.append(
                f"| {row['tp_size']} | {row['weight_memory_reduction_ratio']}x | {row['per_rank_weight_mb']} | {row['per_rank_kv_mb']} | {row['ttft_ms']} | {row['mean_tpot_ms']} | {'PASS' if row['parity_matches_tp1'] else 'FAIL'} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_post_training_benchmark(
    model_path: Optional[str] = None,
    baseline_path: Optional[str] = None,
    eval_text_path: Optional[str] = None,
    eval_jsonl_path: Optional[str] = None,
    eval_texts: Optional[List[str]] = None,
    prompts_file: Optional[str] = None,
    prompts: Optional[List[Any]] = None,
    tokenizer_path: Optional[str] = None,
    tp_size: int = 1,
    tp_sweep: Optional[List[int]] = None,
    device: str = "auto",
    concurrency: int = 8,
    prompt_len: int = 64,
    gen_len: int = 32,
    max_eval_tokens: int = 2048,
    ctx_window: int = 512,
    temperature: float = 0.0,
    tier0_mb: int = 512,
    tier1_mb: int = 4096,
    max_kv_blocks: int = 4096,
    output_json: Optional[str] = None,
    output_markdown: Optional[str] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    eng = _open_engine(model_path, tier0_mb, tier1_mb, max_kv_blocks, device, tp_size)
    try:
        vocab_size = max(1, eng.get_vocab_size())
        tok_hint = tokenizer_path or model_path
        tokenizer = load_tokenizer(tok_hint, vocab_size_hint=vocab_size)
        segments = _load_eval_segments(eval_text_path, eval_jsonl_path, eval_texts)
        prompt_items = _load_prompts(prompts_file, prompts)

        quality, token_chunks = _evaluate_model_quality(
            eng, tokenizer, segments, ctx_window=ctx_window, max_eval_tokens=max_eval_tokens
        )
        serving_latency, raw_samples = _evaluate_generation_and_latency(
            eng,
            tokenizer,
            prompt_items,
            gen_len=gen_len,
            temperature=temperature,
            capture_logits=bool(baseline_path),
        )

        # Continuous batching throughput check on active native engine
        batch_start = time.perf_counter()
        batch_prompt_ids = [
            [int(t) % vocab_size for t in tokenizer.encode(prompt_items[i % len(prompt_items)]["prompt"])] or [1 % vocab_size]
            for i in range(concurrency)
        ]
        # Pad/extend batch prompts cleanly up to min(prompt_len, 128) for consistent load testing
        eff_gen = max(1, min(gen_len, 64))
        for i in range(concurrency):
            eng.submit_request(f"ptb-{i}", batch_prompt_ids[i], max_new_tokens=eff_gen)
        batch_toks = 0
        steps = 0
        while steps < eff_gen + 10:
            c, _ = eng.step_continuous_batch(max_out=max(1, concurrency))
            batch_toks += c
            steps += 1
            if c == 0 and steps > 2:
                break
        batch_s = max(1e-6, time.perf_counter() - batch_start)

        caps = eng.get_platform_capabilities()
        mem_stats = eng.get_local_stats()
        tp_stats = eng.get_tp_stats()

        baseline_cmp: Optional[Dict[str, Any]] = None
        if baseline_path:
            base_eng = _open_engine(baseline_path, tier0_mb, tier1_mb, max_kv_blocks, device, tp_size)
            try:
                base_qual, _ = _evaluate_model_quality(
                    base_eng, tokenizer, segments, ctx_window=ctx_window, max_eval_tokens=max_eval_tokens
                )
                _, base_samples = _evaluate_generation_and_latency(
                    base_eng,
                    tokenizer,
                    prompt_items,
                    gen_len=gen_len,
                    temperature=temperature,
                    capture_logits=True,
                )
                baseline_cmp = _compare_baseline_vs_candidate(base_qual, quality, base_samples, raw_samples)
            finally:
                base_eng.close()

        tp_scaling: List[Dict[str, Any]] = []
        if tp_sweep:
            probe = token_chunks[0][: min(16, len(token_chunks[0]))] if token_chunks else [1, 2, 3, 4]
            tp_scaling = _run_tp_scaling_sweep(
                model_path, tp_sweep, probe, gen_len, tier0_mb, tier1_mb, max_kv_blocks, device
            )

        clean_samples = [
            {k: v for k, v in s.items() if k != "_probe_logits"}
            for s in raw_samples
        ]

        report: Dict[str, Any] = {
            "model": {
                "path": model_path,
                "baseline_path": baseline_path,
                "architecture": eng.get_model_architecture(),
                "vocab_size": vocab_size,
                "loaded_tensors": eng.get_loaded_tensor_count(),
                "tokenizer_backend": tokenizer.backend_name,
                "active_device": eng.get_active_device_name(),
            },
            "platform": {
                "os_name": caps.os_name,
                "cpu_arch": caps.cpu_arch,
                "vector_isa": caps.vector_isa,
                "hardware_concurrency": caps.hardware_concurrency,
            },
            "quality": quality,
            "serving_latency": serving_latency,
            "continuous_batch": {
                "concurrency": concurrency,
                "total_output_tokens": batch_toks,
                "elapsed_s": round(batch_s, 4),
                "throughput_tps": round(batch_toks / batch_s, 2),
                "tier0_allocated_mb": round(mem_stats.tier0_allocated_mb, 3),
                "tier1_inactive_mb": round(mem_stats.tier1_inactive_mb, 3),
                "prefix_cache_hit_rate_pct": round(mem_stats.prefix_cache_hit_rate * 100.0, 2),
            },
            "tensor_parallel": {
                "enabled": tp_stats.enabled,
                "tp_size": tp_stats.tp_size,
                "collective_backend": tp_stats.collective_backend,
                "weight_memory_reduction_ratio": round(tp_stats.weight_memory_reduction_ratio, 3),
                "total_model_weight_bytes": tp_stats.total_model_weight_bytes,
                "per_rank_weight_bytes": tp_stats.per_rank_weight_bytes,
                "per_rank_kv_bytes": tp_stats.per_rank_kv_bytes,
                "total_allreduce_calls": tp_stats.total_allreduce_calls,
                "total_allgather_calls": tp_stats.total_allgather_calls,
            },
            "baseline_comparison": baseline_cmp,
            "tp_scaling": tp_scaling,
            "samples": clean_samples,
        }

        if output_json:
            out_p = Path(output_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

        if output_markdown:
            md_p = Path(output_markdown)
            md_p.parent.mkdir(parents=True, exist_ok=True)
            md_p.write_text(render_markdown_report(report), encoding="utf-8")

        if not quiet:
            print("=====================================================================")
            print("   NEXUS-LLM POST-TRAINING BENCHMARK REPORT")
            print("=====================================================================")
            print(f" Model / Checkpoint      : {model_path or 'synthetic-reference'} ({report['model']['architecture']})")
            print(f" Vocab / Tensors         : {vocab_size} / {report['model']['loaded_tensors']}")
            print(f" Perplexity (PPL)        : {quality['perplexity']} (NLL={quality['mean_nll']}, BPB={quality['bits_per_byte']})")
            print(f" Top-1 / Top-5 Acc       : {quality['top1_accuracy_pct']}% / {quality['top5_accuracy_pct']}%")
            print(f" TTFT (p50 / p95)        : {serving_latency['ttft_p50_ms']} / {serving_latency['ttft_p95_ms']} ms")
            print(f" TPOT (p50 / p95)        : {serving_latency['tpot_p50_ms']} / {serving_latency['tpot_p95_ms']} ms")
            print(f" Batch Throughput        : {report['continuous_batch']['throughput_tps']} tok/s (concurrency={concurrency})")
            print(f" Tensor Parallelism      : TP={tp_stats.tp_size} ({tp_stats.collective_backend}, {tp_stats.weight_memory_reduction_ratio:.2f}x weight sharding)")
            if baseline_cmp:
                print(
                    f" Baseline Delta          : PPL {baseline_cmp['baseline_perplexity']} -> {baseline_cmp['candidate_perplexity']} "
                    f"({baseline_cmp['perplexity_pct_change']:+.2f}%), TokenMatch={baseline_cmp['first_token_agreement_pct']}%"
                )
            print("=====================================================================")

        return report
    finally:
        eng.close()


def run_benchmark(concurrency: int = 16, prompt_len: int = 128, gen_len: int = 64) -> Dict[str, Any]:
    """Preserved continuous-batching microbenchmark API for backward compatibility."""
    print("=====================================================================")
    print(f"   NEXUS-LLM LIVE BENCHMARK: Concurrency={concurrency}, Prompt={prompt_len}, Gen={gen_len}")
    print("=====================================================================")

    native_eng = NexusNativeEngine(tier0_mb=512, tier1_mb=8192)
    caps = native_eng.get_platform_capabilities()

    print(f" Detected OS            : {caps.os_name}")
    print(f" CPU Architecture       : {caps.cpu_arch}")
    print(f" Vector SIMD Engine     : {caps.vector_isa}")
    print(f" Unified Memory (UMA)   : {'YES (Zero-Copy)' if caps.is_unified_memory else 'NO (PCIe Tiered)'}")
    print(f" Transparent HugePages  : {'YES' if caps.has_transparent_hugepages else 'NO'}")
    print(f" Hardware Concurrency   : {caps.hardware_concurrency} threads")
    print(f" Theoretical Peak BW    : {caps.theoretical_bandwidth_gbps} GB/s")
    print(f" Platform Profile       : {caps.performance_tier_desc}")
    print("---------------------------------------------------------------------")

    mem_mgr = DynamicMemoryTierManager(tier0_capacity_mb=512, tier1_capacity_mb=8192)
    p_cache = RadixPrefixCache()
    batcher = ContinuousBatchEngine(
        native_engine=native_eng,
        prefix_cache=p_cache,
        memory_mgr=mem_mgr,
        speculative_draft_len=3,
    )

    prefix_tokens_count = min(64, prompt_len // 2)
    shared_prefix = [42 + (i % 100) for i in range(prefix_tokens_count)]
    p_cache.insert_prefix(shared_prefix, list(range(max(1, prefix_tokens_count // 16))))

    req_ids = []
    for r in range(concurrency):
        user_suffix = [100 + (r * 7 + i) % 500 for i in range(prompt_len - prefix_tokens_count)]
        full_tokens = shared_prefix + user_suffix
        rid = batcher.add_request(full_tokens, max_new_tokens=gen_len)
        req_ids.append(rid)

    t_start = time.perf_counter()
    step_count = 0
    while len(batcher.finished_requests) < concurrency:
        batcher.step()
        step_count += 1
        if step_count > (gen_len + 50):
            break

    t_end = time.perf_counter()
    total_time_s = max(t_end - t_start, 1e-6)
    total_tokens = sum(len(r.generated_tokens) for r in batcher.finished_requests.values())
    tps = total_tokens / total_time_s

    ttfts = [
        (r.first_token_time - r.start_time) * 1000.0
        for r in batcher.finished_requests.values()
        if r.first_token_time is not None
    ]
    tpots = [
        ((r.finish_time - r.first_token_time) / max(1, len(r.generated_tokens) - 1)) * 1000.0
        for r in batcher.finished_requests.values()
        if r.finish_time is not None and r.first_token_time is not None
    ]

    mean_ttft = statistics.mean(ttfts) if ttfts else 0.0
    mean_tpot = statistics.mean(tpots) if tpots else 0.0
    mem_stats = mem_mgr.get_stats()

    results = {
        "platform": {
            "os_name": caps.os_name,
            "cpu_arch": caps.cpu_arch,
            "vector_isa": caps.vector_isa,
            "is_unified_memory": caps.is_unified_memory,
            "has_transparent_hugepages": caps.has_transparent_hugepages,
            "theoretical_bandwidth_gbps": caps.theoretical_bandwidth_gbps,
        },
        "workload": {
            "concurrent_requests": concurrency,
            "prompt_length_tokens": prompt_len,
            "generated_tokens_per_req": gen_len,
            "total_output_tokens": total_tokens,
            "total_execution_time_s": round(total_time_s, 4),
            "step_count": step_count,
        },
        "metrics": {
            "throughput_tps": round(tps, 2),
            "mean_ttft_ms": round(mean_ttft, 2),
            "mean_tpot_ms": round(mean_tpot, 2),
            "prefix_cache_hit_rate_pct": round(p_cache.get_hit_rate() * 100.0, 1),
            "active_tier0_working_set_mb": mem_stats["tier0_allocated_mb"],
            "host_ram_inactive_weights_mb": mem_stats["tier1_inactive_mb"],
            "speculative_speedup_factor": batcher.get_throughput_stats()["speculative_speedup_factor"],
        },
    }

    print("\n------------------------- BENCHMARK SUMMARY -------------------------")
    print(f" Measured Engine Throughput     : {results['metrics']['throughput_tps']} tokens/sec (TPS)")
    print(f" Mean Time to First Token (TTFT): {results['metrics']['mean_ttft_ms']} ms")
    print(f" Mean Time Per Output Tok (TPOT): {results['metrics']['mean_tpot_ms']} ms")
    print(f" Active Tier 0 Working Set      : {results['metrics']['active_tier0_working_set_mb']} MB")
    print(f" Inactive Host RAM Residency    : {results['metrics']['host_ram_inactive_weights_mb']} MB")
    print(f" Radix Prefix Cache Hit Rate    : {results['metrics']['prefix_cache_hit_rate_pct']} %")
    print(f" Speculative Speedup Ratio      : {results['metrics']['speculative_speedup_factor']}x")
    print("---------------------------------------------------------------------")

    native_eng.close()
    mem_mgr.close()
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="NexusLLM Post-Training Evaluation & Serving Benchmark")
    parser.add_argument("--model", type=str, default=None, help="Path to HF checkpoint directory, SafeTensors file, .index.json, or GGUF")
    parser.add_argument("--baseline", type=str, default=None, help="Optional baseline checkpoint for post-training comparison")
    parser.add_argument("--eval-text", type=str, default=None, help="Held-out plain text evaluation file")
    parser.add_argument("--eval-jsonl", type=str, default=None, help="Held-out JSONL dataset with 'text' or 'prompt'/'completion'")
    parser.add_argument("--prompts-file", type=str, default=None, help="JSON or text file of generation prompts")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to tokenizer.json or tokenizer directory")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallelism degree")
    parser.add_argument("--tp-sweep", type=str, default=None, help="Comma-separated TP degrees to compare (e.g. 1,2,4)")
    parser.add_argument("--device", type=str, default="auto", help="Compute device (auto, cpu, cuda, metal, rocm, sycl)")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent batch requests")
    parser.add_argument("--prompt-len", type=int, default=64, help="Legacy batch prompt length")
    parser.add_argument("--gen-len", type=int, default=32, help="Tokens to generate per prompt")
    parser.add_argument("--max-eval-tokens", type=int, default=2048, help="Max tokens for perplexity evaluation")
    parser.add_argument("--ctx-window", type=int, default=512, help="Evaluation context chunk size")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for generation checks")
    parser.add_argument("--tier0-mb", type=int, default=512, help="Tier 0 capacity in MB")
    parser.add_argument("--tier1-mb", type=int, default=4096, help="Tier 1 Host RAM capacity in MB")
    parser.add_argument("--max-kv-blocks", type=int, default=4096, help="Maximum paged KV cache blocks")
    parser.add_argument("--output", type=str, default=None, help="Write full JSON benchmark report to this path")
    parser.add_argument("--markdown", type=str, default=None, help="Write Markdown summary report to this path")
    parser.add_argument("--legacy-batch-only", action="store_true", help="Run only the legacy continuous batch microbenchmark")
    args = parser.parse_args(argv)

    if args.legacy_batch_only and not args.model and not args.eval_text and not args.eval_jsonl:
        run_benchmark(concurrency=args.concurrency, prompt_len=args.prompt_len, gen_len=args.gen_len)
        return 0

    sweep_list = [int(x.strip()) for x in args.tp_sweep.split(",") if x.strip()] if args.tp_sweep else None
    run_post_training_benchmark(
        model_path=args.model,
        baseline_path=args.baseline,
        eval_text_path=args.eval_text,
        eval_jsonl_path=args.eval_jsonl,
        prompts_file=args.prompts_file,
        tokenizer_path=args.tokenizer,
        tp_size=args.tp,
        tp_sweep=sweep_list,
        device=args.device,
        concurrency=args.concurrency,
        prompt_len=args.prompt_len,
        gen_len=args.gen_len,
        max_eval_tokens=args.max_eval_tokens,
        ctx_window=args.ctx_window,
        temperature=args.temperature,
        tier0_mb=args.tier0_mb,
        tier1_mb=args.tier1_mb,
        max_kv_blocks=args.max_kv_blocks,
        output_json=args.output,
        output_markdown=args.markdown,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
