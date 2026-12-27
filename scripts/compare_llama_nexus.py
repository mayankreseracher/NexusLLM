"""Timed side-by-side comparison harness for llama.cpp vs NexusLLM.

Runs both engines on identical ChatML-formatted prompts under a wall-clock timeout
to detect hangs, empty outputs, TPS regressions, and VRAM consumption.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from nexus_llm import NexusNativeEngine  # noqa: E402
from nexus_llm.tokenizer import NexusTokenizer  # noqa: E402

CODING_PROMPT = """You are being evaluated on raw coding ability. Do not use external tools, browse the web, or claim to have run code. Think through edge cases, then provide the requested implementation and tests.

Implement a function that finds the shortest contiguous subarray whose sum is at least a target value.

Requirements:
- Input: an array of integers (which may be negative, zero, or positive) and an integer target.
- Return the length of the shortest qualifying non-empty subarray, or 0 if none exists.
- Aim for O(n) time and O(n) extra space.
- Explain the algorithm and why it handles negative numbers.
- Provide the implementation in Python 3 with type hints.
- Include tests for: a single-element answer, no answer, negative values, zeros, multiple equally short answers, and an empty array.
- State the time and space complexity.
- Do not use a brute-force solution as the primary implementation.

Format your response as:
1. Brief approach
2. Code
3. Tests
4. Complexity"""


def format_chatml(question: str, system_prompt: str = "") -> str:
    sys_block = f"<|im_start|>system\n{system_prompt}<|im_end|>\n" if system_prompt else ""
    return (
        f"{sys_block}"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def run_llama_cpp(
    llama_bin: Path,
    gguf_path: Path,
    chatml_prompt: str,
    max_tokens: int,
    max_ctx: int,
    ngl: int,
    timeout_sec: int,
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", encoding="utf-8", delete=False
    ) as tf:
        tf.write(chatml_prompt)
        prompt_path = Path(tf.name)

    cmd = [
        str(llama_bin),
        "-m", str(gguf_path),
        "-f", str(prompt_path),
        "-n", str(max_tokens),
        "-c", str(max_ctx),
        "-ngl", str(ngl),
        "-no-cnv",
        "--temp", "0",
        "--no-display-prompt",
    ]
    t0 = time.perf_counter()
    status = "ok"
    stdout = ""
    stderr = ""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        elapsed_s = time.perf_counter() - t0
        stdout = proc.stdout.strip()
        stderr = proc.stderr
        if proc.returncode != 0:
            status = f"error_rc_{proc.returncode}"
    except subprocess.TimeoutExpired as exc:
        elapsed_s = time.perf_counter() - t0
        stdout = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        status = f"timeout_{timeout_sec}s"
    finally:
        try:
            prompt_path.unlink(missing_ok=True)
        except Exception:
            pass

    perf_text = stderr + "\n" + stdout
    load_m = re.search(r"load time\s*=\s*([\d.]+)\s*ms", perf_text)
    pe_m = re.search(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second", perf_text)
    ev_m = re.search(r"^\s*.*?\beval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?([\d.inf]+)\s*tokens per second", perf_text, re.M)

    eval_tokens = int(ev_m.group(2)) if ev_m else 0
    if status == "ok" and (not stdout or eval_tokens == 0):
        status = "empty_output"

    return {
        "engine": f"llama.cpp (-ngl {ngl})",
        "status": status,
        "wall_time_s": round(elapsed_s, 3),
        "load_ms": float(load_m.group(1)) if load_m else 0.0,
        "prompt_tokens": int(pe_m.group(2)) if pe_m else 0,
        "prefill_tps": float(pe_m.group(3)) if pe_m else 0.0,
        "generated_tokens": eval_tokens,
        "decode_tps": 0.0 if (not ev_m or "inf" in ev_m.group(3).lower()) else float(ev_m.group(3)),
        "output": stdout,
    }


def run_nexus_llm(
    gguf_path: Path,
    chatml_prompt: str,
    max_tokens: int,
    max_ctx: int,
    saee: bool,
    vram_reserve_mb: int,
    timeout_sec: int,
    force_cpu: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tok = NexusTokenizer.from_path(str(gguf_path))
    prompt_ids = tok.encode(chatml_prompt, add_bos=False)

    eng = NexusNativeEngine(tier0_mb=16, tier1_mb=16, max_kv_blocks=64)
    wired_papers = eng.get_total_wired_paper_count()
    budget_mb = 1112 if saee else 0
    ok = eng.load_model_with_options(
        str(gguf_path),
        max_ctx=max_ctx,
        vram_reserve_mb=vram_reserve_mb,
        force_cpu=force_cpu,
        vram_budget_mb=budget_mb,
    )
    if not ok:
        return {
            "engine": "NexusLLM CPU" if force_cpu else ("NexusLLM SAEE" if saee else "NexusLLM Unified Elastic"),
            "status": "load_failed",
            "wall_time_s": round(time.perf_counter() - t0, 3),
            "wired_papers": wired_papers,
        }

    eos_id = tok.eos_token_id if tok.eos_token_id >= 0 else 248046
    warm_ids = tok.encode(format_chatml("Say ok."), add_bos=False)
    _ = eng.generate_tokens(warm_ids, max_new_tokens=16, temperature=0.0, eos_token_id=eos_id)
    res = eng.generate_tokens(prompt_ids, max_new_tokens=max_tokens, temperature=0.0, eos_token_id=eos_id)
    elapsed_s = time.perf_counter() - t0
    ans = tok.decode(res.tokens).strip()
    hs = eng.get_hybrid_stats()

    status = "ok"
    if not ans or res.generated_count == 0:
        status = "empty_output"
    elif elapsed_s > timeout_sec:
        status = f"timeout_{timeout_sec}s"

    label = (
        "NexusLLM CPU (AVX-512 / AVX2 Host)"
        if force_cpu
        else (
            "NexusLLM Strict Low-VRAM Floor (1.1 GiB)"
            if saee
            else "NexusLLM (Unified Self-Optimizing Elastic Engine)"
        )
    )
    return {
        "engine": label,
        "status": status,
        "wall_time_s": round(elapsed_s, 3),
        "load_ms": round(hs.load_time_ms, 2),
        "vram_used_mib": round(hs.vram_weights_mb + hs.vram_state_mb, 1),
        "vram_free_mib": round(hs.vram_free_after_load_mb, 1),
        "vram_saved_pct": round(hs.vram_reduction_pct, 1),
        "gpu_moe_layers": int(hs.gpu_moe_layers),
        "overflow_moe_layers": int(hs.cpu_overflow_moe_layers),
        "hot_expert_slots": int(hs.hot_expert_cache_slots),
        "predictive_prefetches": int(hs.predictive_prefetches),
        "predictive_hits": int(hs.predictive_hits),
        "elastic_expansions": int(hs.elastic_expansions),
        "pinned_dma_active": bool(hs.pinned_dma_active),
        "dual_stream_overlap_active": bool(hs.dual_stream_overlap_active),
        "prompt_tokens": len(prompt_ids),
        "prefill_tps": round(res.prefill_tps, 2),
        "generated_tokens": int(res.generated_count),
        "decode_tps": round(res.decode_tps, 2),
        "wired_papers": int(wired_papers),
        "output": ans,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, default=Path(os.environ.get("NEXUS_MODEL_PATH", "model.gguf")))
    ap.add_argument("--llama-bin", type=Path, default=Path(os.environ.get("LLAMA_BIN", "llama-completion")))
    ap.add_argument("--system-prompt", type=str, default=os.environ.get("NEXUS_SYSTEM_PROMPT", ""))
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--all-modes", action="store_true", help="Run Unified Elastic, Strict Low-VRAM Floor, and CPU AVX-512 modes")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if not args.gguf.exists():
        print(f"[ERROR] GGUF model not found: {args.gguf}", file=sys.stderr)
        return 1

    chatml = format_chatml(CODING_PROMPT, system_prompt=args.system_prompt)
    results = []

    print(f"[Harness] 1/2 Running llama.cpp (-ngl 28, ChatML, timeout={args.timeout}s)...")
    r_llama = run_llama_cpp(args.llama_bin, args.gguf, chatml, args.max_tokens, args.max_ctx, 28, args.timeout)
    print(f"  -> status={r_llama['status']}, gen={r_llama['generated_tokens']} toks, decode={r_llama['decode_tps']} tok/s, wall={r_llama['wall_time_s']}s")
    results.append(r_llama)

    print(f"[Harness] 2/2 Running Unified Self-Optimizing NexusLLM Engine (timeout={args.timeout}s)...")
    r_nex = run_nexus_llm(args.gguf, chatml, args.max_tokens, args.max_ctx, False, 448, args.timeout)
    print(
        f"  -> status={r_nex['status']}, gen={r_nex['generated_tokens']} toks, "
        f"decode={r_nex['decode_tps']} tok/s, vram={r_nex.get('vram_used_mib')} MiB "
        f"({r_nex.get('vram_saved_pct')}% saved), prefetches={r_nex.get('predictive_prefetches')}, "
        f"pred_hits={r_nex.get('predictive_hits')}, elastic_exp={r_nex.get('elastic_expansions')}, "
        f"dma={r_nex.get('pinned_dma_active')}, overlap={r_nex.get('dual_stream_overlap_active')}, "
        f"wall={r_nex['wall_time_s']}s"
    )
    results.append(r_nex)

    if args.all_modes:
        print(f"[Harness] 3/4 Running NexusLLM Strict Low-VRAM Floor (1.1 GiB, timeout={args.timeout}s)...")
        r_low = run_nexus_llm(args.gguf, chatml, args.max_tokens, args.max_ctx, True, 448, args.timeout, force_cpu=False)
        print(f"  -> status={r_low['status']}, gen={r_low['generated_tokens']} toks, decode={r_low['decode_tps']} tok/s, vram={r_low.get('vram_used_mib')} MiB, wall={r_low['wall_time_s']}s")
        results.append(r_low)

        print(f"[Harness] 4/4 Running NexusLLM CPU AVX-512 Mode (timeout={args.timeout}s)...")
        r_cpu = run_nexus_llm(args.gguf, chatml, min(args.max_tokens, 256), args.max_ctx, False, 448, args.timeout, force_cpu=True)
        print(f"  -> status={r_cpu['status']}, gen={r_cpu['generated_tokens']} toks, decode={r_cpu['decode_tps']} tok/s, vram={r_cpu.get('vram_used_mib')} MiB, wall={r_cpu['wall_time_s']}s")
        results.append(r_cpu)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[Harness] Saved full results + outputs to {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
