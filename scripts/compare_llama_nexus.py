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


def format_chatml(question: str) -> str:
    return (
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
        force_cpu=False,
        vram_budget_mb=budget_mb,
    )
    if not ok:
        return {
            "engine": "NexusLLM SAEE" if saee else "NexusLLM Hybrid",
            "status": "load_failed",
            "wall_time_s": round(time.perf_counter() - t0, 3),
            "wired_papers": wired_papers,
        }

    hs = eng.get_hybrid_stats()
    eos_id = tok.eos_token_id if tok.eos_token_id >= 0 else 248046
    warm_ids = tok.encode(format_chatml("Say ok."), add_bos=False)
    _ = eng.generate_tokens(warm_ids, max_new_tokens=16, temperature=0.0, eos_token_id=eos_id)
    res = eng.generate_tokens(prompt_ids, max_new_tokens=max_tokens, temperature=0.0, eos_token_id=eos_id)
    elapsed_s = time.perf_counter() - t0
    ans = tok.decode(res.tokens).strip()

    status = "ok"
    if not ans or res.generated_count == 0:
        status = "empty_output"
    elif elapsed_s > timeout_sec:
        status = f"timeout_{timeout_sec}s"

    return {
        "engine": "NexusLLM SAEE (1.1 GiB VRAM)" if saee else f"NexusLLM Hybrid (reserve={vram_reserve_mb} MiB)",
        "status": status,
        "wall_time_s": round(elapsed_s, 3),
        "load_ms": round(hs.load_time_ms, 2),
        "vram_used_mib": round(hs.vram_weights_mb + hs.vram_state_mb, 1),
        "vram_free_mib": round(hs.vram_free_after_load_mb, 1),
        "vram_saved_pct": round(hs.vram_reduction_pct, 1),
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
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if not args.gguf.exists():
        print(f"[ERROR] GGUF model not found: {args.gguf}", file=sys.stderr)
        return 1

    chatml = format_chatml(CODING_PROMPT)
    results = []

    print(f"[Harness] 1/3 Running llama.cpp (-ngl 28, ChatML, timeout={args.timeout}s)...")
    r_llama = run_llama_cpp(args.llama_bin, args.gguf, chatml, args.max_tokens, args.max_ctx, 28, args.timeout)
    print(f"  -> status={r_llama['status']}, gen={r_llama['generated_tokens']} toks, decode={r_llama['decode_tps']} tok/s, wall={r_llama['wall_time_s']}s")
    results.append(r_llama)

    print(f"[Harness] 2/3 Running NexusLLM Hybrid (timeout={args.timeout}s)...")
    r_nex = run_nexus_llm(args.gguf, chatml, args.max_tokens, args.max_ctx, False, 448, args.timeout)
    print(f"  -> status={r_nex['status']}, gen={r_nex['generated_tokens']} toks, decode={r_nex['decode_tps']} tok/s, vram={r_nex.get('vram_used_mib')} MiB, papers={r_nex.get('wired_papers')}, wall={r_nex['wall_time_s']}s")
    results.append(r_nex)

    print(f"[Harness] 3/3 Running NexusLLM SAEE Mode (timeout={args.timeout}s)...")
    r_saee = run_nexus_llm(args.gguf, chatml, args.max_tokens, args.max_ctx, True, 448, args.timeout)
    print(f"  -> status={r_saee['status']}, gen={r_saee['generated_tokens']} toks, decode={r_saee['decode_tps']} tok/s, vram={r_saee.get('vram_used_mib')} MiB, papers={r_saee.get('wired_papers')}, wall={r_saee['wall_time_s']}s")
    results.append(r_saee)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[Harness] Saved full results + outputs to {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
