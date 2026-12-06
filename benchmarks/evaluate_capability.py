#!/usr/bin/env python3
"""
Nexus Engine Phase 6: Capability Evaluation Harness
Evaluates quality retention under packed KV (C2) and Spin (C1) vs Baseline (C0).
Produces <prompt>_<config>.code artifacts, raw structural stats, and divergence metrics.

Adheres strictly to the harness contract:
- Raw structural statistics only (no PASS/FAIL on code quality).
- Token-level divergence vs llama.cpp ref_tokens_<P>.json.
- Mechanical sanity flags: has_nan, is_valid_utf8, is_degraded, is_structural_collapse.
- Explicit reporting of reference artifacts (MISSING when not provided).
"""

import os
import sys
import json
import re
import argparse
from typing import List, Dict, Any, Optional

try:
    import gguf
except ImportError:
    gguf = None

CONFIGS = ["C0", "C1", "C2"]
ALL_PROMPTS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]
CAPABILITY_PROMPTS = ["P5", "P6", "P7"]

# Expected terms for capability prompts (contains-expect boolean checks)
PROMPT_EXPECT_TERMS = {
    "P5": ["kernel", "for", "void", "float"],
    "P6": ["head_dim", "cache", "block", "attention"],
    "P7": ["mxfp4", "scale", "group", "ulp"]
}

class GGUFVocabDetokenizer:
    """Fixed ID -> string detokenizer using GGUF tokenizer.ggml.tokens metadata."""
    def __init__(self, gguf_path: Optional[str] = None):
        self.gguf_path = gguf_path
        self.vocab: List[bytes] = []
        self.map_name = "tokenizer.ggml.tokens (raw UTF-8 with byte fallback / byte-BPE replacement)"
        if gguf_path and gguf and os.path.exists(gguf_path):
            try:
                reader = gguf.GGUFReader(gguf_path)
                field = reader.fields.get("tokenizer.ggml.tokens")
                if field:
                    for idx in field.data:
                        self.vocab.append(bytes(field.parts[idx]))
                print(f"[Detokenizer] Loaded {len(self.vocab)} tokens from {gguf_path} ({self.map_name})")
            except Exception as e:
                print(f"[Detokenizer] Error loading GGUF vocab: {e}")

    def decode_token(self, token_id: int) -> str:
        if 0 <= token_id < len(self.vocab):
            raw = self.vocab[token_id]
            try:
                # Replace byte-BPE 'Ġ' (0xC4 0xA0) with space
                return raw.decode("utf-8", errors="replace").replace("\u0120", " ")
            except Exception:
                return f"<token_{token_id}>"
        return f"<id_{token_id}>"

    def decode_sequence(self, token_ids: List[int]) -> str:
        return "".join(self.decode_token(tid) for tid in token_ids)


class StructureAnalyzer:
    """Calculates objective code & textual structure metrics."""
    @staticmethod
    def analyze(text: str, expected_terms: Optional[List[str]] = None) -> Dict[str, Any]:
        # 1. Code fences count (e.g. ```)
        fences_count = text.count("```")
        
        # 2. Braces balance
        open_braces = text.count("{")
        close_braces = text.count("}")
        braces_balanced = (open_braces == close_braces)
        
        # 3. C Function pattern match (e.g. void func(...) { or float* kernel(...) {)
        fn_pattern = re.compile(
            r'\b(?:void|int|float|double|uint\w*|size_t|bool)\s+\*?\s*\w+\s*\([^)]*\)\s*\{',
            re.MULTILINE
        )
        functions = fn_pattern.findall(text)
        function_count = len(functions)
        
        # 4. Sentence count
        sentence_pattern = re.compile(r'[A-Z][^.!?]*[.!?]')
        sentences = sentence_pattern.findall(text)
        sentence_count = len(sentences)
        
        # 5. Contains-expect strings (report boolean, not pass/fail)
        contains_expect = {}
        if expected_terms:
            for term in expected_terms:
                contains_expect[term] = (term.lower() in text.lower())
                
        # 6. Mechanical Sanity checks
        is_valid_utf8 = True
        try:
            text.encode("utf-8").decode("utf-8")
        except UnicodeError:
            is_valid_utf8 = False
            
        # Degraded if text is invalid UTF-8 or has neither sentences nor code fences
        is_degraded = (not is_valid_utf8) or (sentence_count == 0 and fences_count == 0)

        return {
            "code_fences_count": fences_count,
            "open_braces": open_braces,
            "close_braces": close_braces,
            "braces_balanced": braces_balanced,
            "function_count": function_count,
            "sentence_count": sentence_count,
            "contains_expect": contains_expect,
            "is_valid_utf8": is_valid_utf8,
            "is_degraded": is_degraded
        }


class DivergenceAnalyzer:
    """Calculates token-level divergence against reference token sequences."""
    @staticmethod
    def compare(gen_tokens: List[int], ref_tokens: Optional[List[int]]) -> Dict[str, Any]:
        if ref_tokens is None or len(ref_tokens) == 0:
            return {
                "first_divergence_index": -1,
                "divergence_rate": 0.0,
                "ref_available": False
            }
            
        mismatches = 0
        first_div = -1
        cmp_len = min(len(gen_tokens), len(ref_tokens))
        
        for i in range(cmp_len):
            if gen_tokens[i] != ref_tokens[i]:
                if first_div == -1:
                    first_div = i
                mismatches += 1
                
        len_diff = abs(len(gen_tokens) - len(ref_tokens))
        total_mismatches = mismatches + len_diff
        total_tokens = max(len(gen_tokens), len(ref_tokens))
        rate = (total_mismatches / total_tokens) if total_tokens > 0 else 0.0

        return {
            "first_divergence_index": first_div,
            "divergence_rate": rate,
            "ref_available": True
        }


def check_structural_collapse(c0_stats: Dict[str, Any], c2_stats: Dict[str, Any]) -> bool:
    """
    Automated mechanical flag: STRUCTURAL_COLLAPSE.
    Triggers if from C0 -> C2:
      - code fences collapse from >0 to 0
      - braces were balanced in C0 and become unbalanced in C2
      - sentence count collapses from >0 to 0
    """
    if c0_stats.get("code_fences_count", 0) > 0 and c2_stats.get("code_fences_count", 0) == 0:
        return True
    if c0_stats.get("braces_balanced", True) and not c2_stats.get("braces_balanced", True):
        return True
    if c0_stats.get("sentence_count", 0) > 0 and c2_stats.get("sentence_count", 0) == 0:
        return True
    return False


def check_reference_status(ref_dir: str) -> Dict[str, Any]:
    """Inspects reference artifacts in ref_dir and returns exact existence status."""
    status = {}
    prompts_json = os.path.join(ref_dir, "prompts.json")
    status["prompts.json"] = "PRESENT" if os.path.exists(prompts_json) else "MISSING"
    
    status["ref_tokens"] = {}
    for p in ALL_PROMPTS:
        p_path = os.path.join(ref_dir, f"ref_tokens_{p}.json")
        status["ref_tokens"][p] = "PRESENT" if os.path.exists(p_path) else "MISSING"
        
    status["ref_logits"] = {}
    for p in ALL_PROMPTS:
        p_path = os.path.join(ref_dir, f"ref_logits_{p}.json")
        status["ref_logits"][p] = "PRESENT" if os.path.exists(p_path) else "MISSING"
        
    kv_bytes_path = os.path.join(ref_dir, "ref_kv_bytes.txt")
    status["ref_kv_bytes.txt"] = "PRESENT" if os.path.exists(kv_bytes_path) else "MISSING"
    return status


def run_capability_evaluation(
    ref_dir: str,
    results_dir: str,
    out_dir: str,
    gguf_path: Optional[str] = None
) -> Dict[str, Any]:
    """Processes benchmark run outputs across configs and generates artifacts and metrics."""
    os.makedirs(out_dir, exist_ok=True)
    detokenizer = GGUFVocabDetokenizer(gguf_path)
    ref_status = check_reference_status(ref_dir)
    
    # Load reference tokens if available
    ref_tokens_data = {}
    for p in ALL_PROMPTS:
        ref_p_path = os.path.join(ref_dir, f"ref_tokens_{p}.json")
        if os.path.exists(ref_p_path):
            try:
                with open(ref_p_path, "r", encoding="utf-8") as f:
                    ref_tokens_data[p] = json.load(f)
            except Exception as e:
                print(f"[Warning] Failed to load {ref_p_path}: {e}")

    report: Dict[str, Any] = {
        "detokenizer_map": detokenizer.map_name,
        "vocab_size": len(detokenizer.vocab),
        "reference_status": ref_status,
        "prompts": {}
    }

    # Evaluate each prompt
    for p in ALL_PROMPTS:
        report["prompts"][p] = {}
        config_stats = {}
        
        for cfg in CONFIGS:
            # Result token file: results_dir/<prompt>_<config>_tokens.json or <prompt>_<config>.json
            result_file = os.path.join(results_dir, f"{p}_{cfg}_tokens.json")
            if not os.path.exists(result_file):
                result_file = os.path.join(results_dir, f"{p}_{cfg}.json")
                
            if not os.path.exists(result_file):
                report["prompts"][p][cfg] = {
                    "status": "NOT_RUN",
                    "artifact": None
                }
                continue

            try:
                with open(result_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                report["prompts"][p][cfg] = {
                    "status": "ERROR_READING",
                    "error": str(e)
                }
                continue

            gen_tokens = data.get("tokens", [])
            has_nan = data.get("has_nan", False)
            perf_metrics = {
                "prefill_ms": data.get("prefill_ms"),
                "ttft_ms": data.get("ttft_ms"),
                "tokens_per_sec": data.get("tokens_per_sec"),
                "p50_us": data.get("p50_us"),
                "p99_us": data.get("p99_us")
            }

            # Detokenize text
            detok_text = detokenizer.decode_sequence(gen_tokens)
            
            # Emit <prompt>_<config>.code artifact
            code_artifact_path = os.path.join(out_dir, f"{p}_{cfg}.code")
            with open(code_artifact_path, "w", encoding="utf-8") as f:
                f.write(f"// Prompt: {p} | Config: {cfg}\n")
                f.write(f"// Detokenizer Map: {detokenizer.map_name}\n")
                f.write(f"// Token count: {len(gen_tokens)}\n")
                f.write(f"// Token IDs: {json.dumps(gen_tokens)}\n\n")
                f.write(detok_text)

            # Analyze structure
            expected_terms = PROMPT_EXPECT_TERMS.get(p, [])
            struct_stats = StructureAnalyzer.analyze(detok_text, expected_terms)
            config_stats[cfg] = struct_stats

            # Compare divergence against reference if available
            ref_t = ref_tokens_data.get(p)
            if isinstance(ref_t, dict):
                ref_t = ref_t.get("tokens", [])
            div_stats = DivergenceAnalyzer.compare(gen_tokens, ref_t)

            report["prompts"][p][cfg] = {
                "status": "EVALUATED",
                "code_artifact": os.path.basename(code_artifact_path),
                "token_count": len(gen_tokens),
                "has_nan": has_nan,
                "perf_metrics": perf_metrics,
                "structure_stats": struct_stats,
                "divergence": div_stats
            }

        # Mechanical check: STRUCTURAL_COLLAPSE between C0 and C2
        c0_s = config_stats.get("C0")
        c2_s = config_stats.get("C2")
        is_collapsed = False
        if c0_s and c2_s:
            is_collapsed = check_structural_collapse(c0_s, c2_s)
        report["prompts"][p]["is_structural_collapse"] = is_collapsed

    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate capability and quality retention across C0/C1/C2.")
    parser.add_argument("--ref-dir", default="benchmarks/reference", help="Reference artifacts directory")
    parser.add_argument("--results-dir", default="benchmarks/results", help="Engine results directory")
    parser.add_argument("--out-dir", default="benchmarks/results", help="Output directory for .code artifacts")
    parser.add_argument("--gguf-path", default=os.environ.get("NEXUS_MODEL_PATH", "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf"), help="Path to GGUF model")
    parser.add_argument("--check-ref-only", action="store_true", help="Audit reference directory only")
    args = parser.parse_args()

    print("=== Nexus Engine Phase 6: Capability Evaluation Harness ===")
    if args.check_ref_only:
        ref_status = check_reference_status(args.ref_dir)
        print(json.dumps(ref_status, indent=2))
        return

    report = run_capability_evaluation(
        ref_dir=args.ref_dir,
        results_dir=args.results_dir,
        out_dir=args.out_dir,
        gguf_path=args.gguf_path
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
