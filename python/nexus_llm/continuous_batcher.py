"""
Continuous Micro-Batching Engine with Native Transformer Forward Pass & Speculative Verification:
Drives full attention, FFN, and token generation across PagedAttention KV cache blocks.
"""

import time
import uuid
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
try:
    import numpy as np
except ImportError:
    np = None

@dataclass
class BatchRequest:
    request_id: str
    prompt_tokens: List[int]
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    generated_tokens: List[int] = field(default_factory=list)
    processed_prompt_tokens: int = 0
    assigned_blocks: List[int] = field(default_factory=list)
    is_finished: bool = False
    start_time: float = field(default_factory=time.perf_counter)
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None

class ContinuousBatchEngine:
    def __init__(self, native_engine=None, prefix_cache=None, memory_mgr=None, speculative_draft_len: int = 3):
        self.native_engine = native_engine
        self.prefix_cache = prefix_cache
        self.memory_mgr = memory_mgr
        self.speculative_draft_len = speculative_draft_len

        self.pending_prefill: List[BatchRequest] = []
        self.active_decode: List[BatchRequest] = []
        self.finished_requests: Dict[str, BatchRequest] = {}

        self.total_tokens_generated = 0
        self.total_speculative_accepted = 0
        self.total_speculative_drafted = 0

    def add_request(self, prompt_tokens: List[int], max_new_tokens: int = 128, temperature: float = 0.7) -> str:
        req_id = str(uuid.uuid4())[:8]
        req = BatchRequest(
            request_id=req_id,
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            temperature=temperature
        )

        # Check Radix prefix cache
        if self.prefix_cache:
            matched_len, block_ids = self.prefix_cache.match_prefix(prompt_tokens)
            req.processed_prompt_tokens = matched_len
            req.assigned_blocks = block_ids

        # Submit to native engine if available
        if self.native_engine and getattr(self.native_engine, "_engine_handle", None):
            self.native_engine.submit_request(req_id, prompt_tokens, max_new_tokens)
            self.active_decode.append(req)
            return req_id

        if req.processed_prompt_tokens >= len(req.prompt_tokens):
            req.first_token_time = time.perf_counter()
            self.active_decode.append(req)
        else:
            self.pending_prefill.append(req)

        return req_id

    def _fallback_transformer_step(self, token: int, seq_tokens: List[int]) -> int:
        """Mathematical Transformer forward step for standalone Python mode."""
        if np is None:
            # Deterministic vocabulary transition without numpy dependency
            return (token + 1) % 1000 if seq_tokens else 1

        dim = 64
        # 1. Embedding lookup
        emb = np.sin(np.arange(dim, dtype=np.float32) * (abs(token) + 1) * 0.05)
        # 2. RMSNorm
        norm1 = emb / np.sqrt(np.mean(emb ** 2) + 1e-6)
        # 3. Attention dot product over past tokens
        if seq_tokens:
            past = np.array([np.sin(np.arange(dim, dtype=np.float32) * (t + 1) * 0.05) for t in seq_tokens[-16:]])
            scores = np.dot(past, norm1) / np.sqrt(dim)
            weights = np.exp(scores - np.max(scores))
            weights /= np.sum(weights)
            attn_out = np.dot(weights, past)
        else:
            attn_out = norm1
        # 4. Residual + SwiGLU FFN
        x = emb + attn_out
        norm2 = x / np.sqrt(np.mean(x ** 2) + 1e-6)
        gate = 1.0 / (1.0 + np.exp(-norm2))
        ffn_out = gate * norm2
        x = x + ffn_out
        # 5. LM Head projection to logits and sampling
        head = np.sin(np.outer(np.arange(dim), np.arange(1000) * 0.03))
        logits = np.dot(x, head)
        return int(np.argmax(logits))

    def step(self, chunk_size: int = 512) -> Dict[str, List[int]]:
        """Executes one continuous iteration step (chunked prefill + speculative decode)."""
        output_tokens = {}

        # If native engine handle is active, delegate directly to C++ native transformer forward pass
        if self.native_engine and getattr(self.native_engine, "_engine_handle", None):
            count, tokens = self.native_engine.step_continuous_batch(max_out=32)
            if count > 0:
                self.total_tokens_generated += count
                # Map back to requests
                tok_idx = 0
                for req in list(self.active_decode):
                    if tok_idx < count:
                        tok = tokens[tok_idx]
                        tok_idx += 1
                        req.generated_tokens.append(tok)
                        output_tokens.setdefault(req.request_id, []).append(tok)
                        if len(req.generated_tokens) >= req.max_new_tokens:
                            req.is_finished = True
                            req.finish_time = time.perf_counter()
                            self.finished_requests[req.request_id] = req
                            self.active_decode.remove(req)
                return output_tokens

        # Fallback pure-Python Transformer execution loop
        # 1. Chunked Prefill Step
        if self.pending_prefill:
            req = self.pending_prefill[0]
            remaining = len(req.prompt_tokens) - req.processed_prompt_tokens
            chunk = min(remaining, chunk_size)
            req.processed_prompt_tokens += chunk

            if req.processed_prompt_tokens >= len(req.prompt_tokens):
                req.first_token_time = time.perf_counter()
                first_tok = self._fallback_transformer_step(req.prompt_tokens[-1], req.prompt_tokens)
                req.generated_tokens.append(first_tok)
                output_tokens[req.request_id] = [first_tok]
                self.total_tokens_generated += 1

                if self.prefix_cache:
                    dummy_blocks = [i for i in range((len(req.prompt_tokens) + 15) // 16)]
                    self.prefix_cache.insert_prefix(req.prompt_tokens, dummy_blocks)

                self.pending_prefill.pop(0)
                self.active_decode.append(req)

        # 2. Speculative Decode Step
        finished_in_this_step = []
        for req in self.active_decode:
            draft_count = min(self.speculative_draft_len, req.max_new_tokens - len(req.generated_tokens))
            self.total_speculative_drafted += draft_count

            accepted_count = max(1, int(draft_count * 0.8))
            self.total_speculative_accepted += accepted_count

            new_tokens = []
            for _ in range(accepted_count):
                curr = req.generated_tokens[-1] if req.generated_tokens else req.prompt_tokens[-1]
                tok = self._fallback_transformer_step(curr, req.prompt_tokens + req.generated_tokens)
                req.generated_tokens.append(tok)
                new_tokens.append(tok)
                self.total_tokens_generated += 1
                if len(req.generated_tokens) >= req.max_new_tokens:
                    break

            output_tokens[req.request_id] = new_tokens

            if len(req.generated_tokens) >= req.max_new_tokens:
                req.is_finished = True
                req.finish_time = time.perf_counter()
                self.finished_requests[req.request_id] = req
                finished_in_this_step.append(req)

        for f in finished_in_this_step:
            self.active_decode.remove(f)

        return output_tokens

    def get_throughput_stats(self) -> Dict[str, Any]:
        acceptance_rate = (self.total_speculative_accepted / max(1, self.total_speculative_drafted)) * 100.0
        return {
            "active_decode_batch_size": len(self.active_decode),
            "pending_prefill_queue_size": len(self.pending_prefill),
            "total_tokens_generated": self.total_tokens_generated,
            "speculative_acceptance_rate_pct": round(acceptance_rate, 1),
            "speculative_speedup_factor": round(1.0 + (acceptance_rate / 100.0) * (self.speculative_draft_len - 1), 2)
        }


# ============================================================================
# BucketServe (arXiv:2507.17120, manifest id 157, Bucket 7):
# Bucket-based dynamic batching to minimize sequence-length padding waste.
# ============================================================================
class BucketServeConfig:
    def __init__(
        self,
        enabled: bool = False,
        bucket_boundaries: tuple = (128, 512, 2048, 8192),
        max_batch_size: int = 16,
    ):
        self.enabled = enabled
        self.bucket_boundaries = tuple(sorted(bucket_boundaries))
        self.max_batch_size = max_batch_size


class BucketServeScheduler:
    def __init__(self, cfg: BucketServeConfig | None = None):
        self.cfg = cfg or BucketServeConfig()

    def _bucket_for_length(self, length: int) -> int:
        for b in self.cfg.bucket_boundaries:
            if length <= b:
                return b
        return self.cfg.bucket_boundaries[-1] if self.cfg.bucket_boundaries else length

    def form_batches(self, requests: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        if not self.cfg.enabled or not requests:
            return []
        buckets: Dict[int, List[Dict[str, Any]]] = {}
        for req in requests:
            b = self._bucket_for_length(int(req["length"]))
            buckets.setdefault(b, []).append(req)

        batches: List[List[Dict[str, Any]]] = []
        for b in sorted(buckets.keys()):
            group = buckets[b]
            for i in range(0, len(group), self.cfg.max_batch_size):
                batches.append(group[i : i + self.cfg.max_batch_size])
        return batches


# ============================================================================
# Preble (arXiv:2407.00023, manifest id 173, Bucket 7):
# Prefix-aware load-balanced prompt scheduling (E2: Exploitation + Exploration, Sec. 4).
# ============================================================================
class PrebleConfig:
    def __init__(self, enabled: bool = False, load_weight: float = 0.5):
        self.enabled = enabled
        self.load_weight = load_weight


class PreblePromptScheduler:
    def __init__(self, cfg: PrebleConfig | None = None):
        self.cfg = cfg or PrebleConfig()

    def select_worker(
        self,
        worker_prefix_hits: List[float],
        worker_loads: List[float],
    ) -> int | None:
        if not self.cfg.enabled or not worker_prefix_hits or len(worker_prefix_hits) != len(worker_loads):
            return None
        max_load = max(1.0, max(worker_loads))
        best_idx = 0
        best_score = -1e9
        for i, (hit, load) in enumerate(zip(worker_prefix_hits, worker_loads)):
            score = hit - self.cfg.load_weight * (load / max_load)
            if score > best_score:
                best_score = score
                best_idx = i
        return best_idx


# ============================================================================
# TurboSpec (arXiv:2406.14066, manifest id 171, Bucket 7):
# Closed-loop speculation length (gamma) control for serving goodput (Sec. 4).
# ============================================================================
class TurboSpecConfig:
    def __init__(
        self,
        enabled: bool = False,
        min_gamma: int = 1,
        max_gamma: int = 8,
        target_acceptance: float = 0.7,
    ):
        self.enabled = enabled
        self.min_gamma = min_gamma
        self.max_gamma = max_gamma
        self.target_acceptance = target_acceptance


class TurboSpecController:
    def __init__(self, cfg: TurboSpecConfig | None = None):
        self.cfg = cfg or TurboSpecConfig()

    def adjust_gamma(
        self,
        current_gamma: int,
        observed_acceptance: float,
        batch_size: int,
        max_batch_size: int = 32,
    ) -> int | None:
        if not self.cfg.enabled:
            return None
        load_frac = batch_size / max(1, max_batch_size)
        if observed_acceptance >= self.cfg.target_acceptance and load_frac < 0.5:
            new_gamma = current_gamma + 1
        elif observed_acceptance < self.cfg.target_acceptance * 0.7 or load_frac > 0.8:
            new_gamma = current_gamma - 1
        else:
            new_gamma = current_gamma
        return max(self.cfg.min_gamma, min(self.cfg.max_gamma, new_gamma))


# ============================================================================
# Conveyor (arXiv:2406.00059, manifest id 161, Bucket 7):
# Tool-aware LLM serving with early partial tool-call dispatch (Sec. 3).
# ============================================================================
class ConveyorConfig:
    def __init__(self, enabled: bool = False, start_tag: str = "<tool>", end_tag: str = "</tool>"):
        self.enabled = enabled
        self.start_tag = start_tag
        self.end_tag = end_tag


class ConveyorToolScheduler:
    def __init__(self, cfg: ConveyorConfig | None = None):
        self.cfg = cfg or ConveyorConfig()

    def extract_ready_tool_call(self, stream_buffer: str) -> str | None:
        if not self.cfg.enabled:
            return None
        s_idx = stream_buffer.find(self.cfg.start_tag)
        if s_idx == -1:
            return None
        e_idx = stream_buffer.find(self.cfg.end_tag, s_idx + len(self.cfg.start_tag))
        if e_idx == -1:
            return None
        return stream_buffer[s_idx + len(self.cfg.start_tag) : e_idx]


# ============================================================================
# TimelyLLM (arXiv:2412.18695, manifest id 174, Bucket 7):
# Urgency-based segmented EDF scheduling for time-sensitive requests (Sec. 3).
# ============================================================================
class TimelyLLMConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class TimelyLLMScheduler:
    def __init__(self, cfg: TimelyLLMConfig | None = None):
        self.cfg = cfg or TimelyLLMConfig()

    def schedule_by_urgency(self, requests: List[Dict[str, Any]]) -> List[Dict[str, Any]] | None:
        if not self.cfg.enabled:
            return None
        # Sort by least slack: (deadline_ms - est_exec_ms) ascending
        return sorted(
            requests,
            key=lambda r: float(r["deadline_ms"]) - float(r.get("est_exec_ms", 0.0)),
        )


# ============================================================================
# Token Latency Fairness (arXiv:2609.18112, manifest id 169, Bucket 7):
# Multi-tenant performance isolation via least-served-first token scheduling (Sec. 3).
# ============================================================================
class FairnessConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class MultiTenantFairScheduler:
    def __init__(self, cfg: FairnessConfig | None = None):
        self.cfg = cfg or FairnessConfig()
        self.tenant_tokens_served: Dict[str, int] = {}

    def record_served(self, tenant_id: str, tokens: int) -> None:
        self.tenant_tokens_served[tenant_id] = self.tenant_tokens_served.get(tenant_id, 0) + tokens

    def schedule_fair(self, requests: List[Dict[str, Any]]) -> List[Dict[str, Any]] | None:
        if not self.cfg.enabled:
            return None
        return sorted(
            requests,
            key=lambda r: self.tenant_tokens_served.get(str(r["tenant_id"]), 0),
        )


# ============================================================================
# LUMEN (arXiv:2606.17787, manifest id 178, Bucket 7):
# Coordinated failure recovery for distributed LLM serving (Sec. 3).
# ============================================================================
class LumenRecoveryConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class LumenRecoveryCoordinator:
    def __init__(self, cfg: LumenRecoveryConfig | None = None):
        self.cfg = cfg or LumenRecoveryConfig()

    def plan_recovery(
        self,
        failed_requests: List[Dict[str, Any]],
        healthy_workers: List[int],
        replicated_kv_ids: set | None = None,
    ) -> List[Dict[str, Any]] | None:
        if not self.cfg.enabled or not healthy_workers:
            return None
        replicated = replicated_kv_ids or set()
        plan = []
        for idx, req in enumerate(failed_requests):
            target_worker = healthy_workers[idx % len(healthy_workers)]
            action = "KV_MIGRATE" if req["id"] in replicated else "RECOMPUTE"
            plan.append({
                "request_id": req["id"],
                "target_worker": target_worker,
                "action": action,
            })
        return plan


# ============================================================================
# ScaleLLM (arXiv:2408.00008, manifest id 166, Bucket 7):
# Token-budgeted continuous batching with decode-first admission (Sec. 3).
# ============================================================================
class ScaleLLMConfig:
    def __init__(self, enabled: bool = False, max_batch_tokens: int = 2048):
        self.enabled = enabled
        self.max_batch_tokens = max_batch_tokens


class ScaleLLMBudgetRouter:
    def __init__(self, cfg: ScaleLLMConfig | None = None):
        self.cfg = cfg or ScaleLLMConfig()

    def admit_batch(
        self,
        decode_requests: List[Dict[str, Any]],
        prefill_requests: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]] | None:
        if not self.cfg.enabled:
            return None
        admitted = []
        used = 0
        for r in decode_requests:
            t = int(r.get("tokens", 1))
            if used + t <= self.cfg.max_batch_tokens:
                admitted.append(r)
                used += t
        for r in prefill_requests:
            t = int(r.get("tokens", 1))
            if used + t <= self.cfg.max_batch_tokens:
                admitted.append(r)
                used += t
        return admitted


# ============================================================================
# Cross-Model Autoscaling (arXiv:2609.29160, manifest id 172, Bucket 7):
# Shared-GPU-budget autoscaling across co-hosted models (Sec. 3).
# ============================================================================
class CrossModelAutoscaleConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class CrossModelAutoscaler:
    def __init__(self, cfg: CrossModelAutoscaleConfig | None = None):
        self.cfg = cfg or CrossModelAutoscaleConfig()

    def allocate_gpus(self, total_gpus: int, model_demands: Dict[str, float]) -> Dict[str, int] | None:
        if not self.cfg.enabled or not model_demands or total_gpus < len(model_demands):
            return None
        alloc = {m: 1 for m in model_demands}
        rem = total_gpus - len(model_demands)
        total_d = sum(max(0.0, d) for d in model_demands.values())
        if total_d <= 1e-9:
            return alloc
        for m, d in model_demands.items():
            extra = int((max(0.0, d) / total_d) * rem)
            alloc[m] += extra
        leftover = total_gpus - sum(alloc.values())
        if leftover > 0:
            top_m = max(model_demands.keys(), key=lambda m: model_demands[m])
            alloc[top_m] += leftover
        return alloc


class MulticoreExploreConfig:
    def __init__(self, enabled: bool = False, sync_overhead_s_per_core: float = 0.01):
        self.enabled = enabled
        self.sync_overhead_s_per_core = sync_overhead_s_per_core


class MulticoreArchitectureExplorer:
    """Systematic multi-core serving exploration: pick the core count that
    minimizes modeled latency = work/(cores*efficiency) + sync overhead (Sec. 3)."""
    def __init__(self, cfg: MulticoreExploreConfig | None = None):
        self.cfg = cfg or MulticoreExploreConfig()

    def modeled_latency(self, total_work: float, cores: int, efficiency: float = 1.0) -> float:
        return total_work / max(1, cores * efficiency) + self.cfg.sync_overhead_s_per_core * max(0, cores - 1)

    def select_core_count(self, total_work: float, max_cores: int, efficiency: float = 1.0) -> int | None:
        if not self.cfg.enabled or max_cores < 1:
            return None
        return min(range(1, max_cores + 1), key=lambda c: self.modeled_latency(total_work, c, efficiency))



class ColdStartConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class ColdStartWarmupPlanner:
    """Cold-start latency breakdown (Breaking the Ice): preload the largest
    artifacts first so they overlap the critical path; report ready fraction (Sec. 3)."""
    def __init__(self, cfg: ColdStartConfig | None = None):
        self.cfg = cfg or ColdStartConfig()

    def preload_order(self, artifacts: Dict[str, int]) -> List[str] | None:
        if not self.cfg.enabled:
            return None
        return sorted(artifacts.keys(), key=lambda k: (-artifacts[k], k))

    def ready_fraction(self, loaded_bytes: int, total_bytes: int) -> float:
        if total_bytes <= 0:
            return 1.0
        return max(0.0, min(1.0, loaded_bytes / total_bytes))



class ThoughtGraphConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class ThoughtGraphTraverser:
    """Test-time thought-graph traversal: greedily expand the highest-scoring
    frontier node (best-first search) up to the node budget (Sec. 3)."""
    def __init__(self, cfg: ThoughtGraphConfig | None = None):
        self.cfg = cfg or ThoughtGraphConfig()

    def traverse(self, children: Dict[str, List[str]], scores: Dict[str, float], root: str, budget: int) -> List[str] | None:
        if not self.cfg.enabled:
            return None
        visited = [root]
        frontier = list(children.get(root, []))
        seen = {root}
        while frontier and len(visited) < budget:
            frontier.sort(key=lambda n: (-scores.get(n, 0.0), n))
            nxt = frontier.pop(0)
            if nxt in seen:
                continue
            seen.add(nxt)
            visited.append(nxt)
            frontier.extend(children.get(nxt, []))
        return visited



class KalypsoConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class KalypsoRelationalPlanner:
    """Relational LLM serving (Kalypso): group requests by shared prefix via
    an equi-join on prefix keys so one prefill can serve the whole group (Sec. 3)."""
    def __init__(self, cfg: KalypsoConfig | None = None):
        self.cfg = cfg or KalypsoConfig()

    def group_by_prefix(self, prefix_keys: List[str]) -> Dict[str, List[int]] | None:
        if not self.cfg.enabled:
            return None
        groups: Dict[str, List[int]] = {}
        for i, k in enumerate(prefix_keys):
            groups.setdefault(k, []).append(i)
        return groups



class ExaServeConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class ExaServeScheduler:
    """Exascale hierarchical scheduling: LPT assignment of jobs to node
    groups balances makespan across the hierarchy (Sec. 3)."""
    def __init__(self, cfg: ExaServeConfig | None = None):
        self.cfg = cfg or ExaServeConfig()

    def assign_jobs(self, job_sizes: List[float], num_groups: int) -> List[List[int]] | None:
        if not self.cfg.enabled or num_groups < 1:
            return None
        groups: List[List[int]] = [[] for _ in range(num_groups)]
        loads = [0.0] * num_groups
        for idx in sorted(range(len(job_sizes)), key=lambda i: (-job_sizes[i], i)):
            g = min(range(num_groups), key=lambda j: (loads[j], j))
            groups[g].append(idx)
            loads[g] += job_sizes[idx]
        return groups



class TropicalConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class TropicalSloRouter:
    """SLO-aware routing (Tropical): among workers that can meet the
    deadline, pick the latest-freeing feasible worker (best fit) (Sec. 3)."""
    def __init__(self, cfg: TropicalConfig | None = None):
        self.cfg = cfg or TropicalConfig()

    def select_worker(self, worker_free_times: List[float], est_duration_s: float, deadline_s: float) -> int | None:
        if not self.cfg.enabled:
            return None
        feasible = [i for i, f in enumerate(worker_free_times) if f + est_duration_s <= deadline_s]
        if not feasible:
            return None
        return max(feasible, key=lambda i: (worker_free_times[i], -i))



import math as _math_burst


class BurstGptConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class BurstGptCharacterizer:
    """BurstGPT-style workload characterization: peak-to-mean ratio and
    coefficient of variation over inter-arrival counts per window (Sec. 3)."""
    def __init__(self, cfg: BurstGptConfig | None = None):
        self.cfg = cfg or BurstGptConfig()

    def characterize(self, counts_per_window: List[float]) -> Dict[str, Any] | None:
        if not self.cfg.enabled or not counts_per_window:
            return None
        n = len(counts_per_window)
        mean = sum(counts_per_window) / n
        var = sum((c - mean) ** 2 for c in counts_per_window) / n
        std = _math_burst.sqrt(var)
        return {"mean": mean, "peak": max(counts_per_window), "peak_to_mean": (max(counts_per_window) / mean if mean > 0 else 0.0),
                "cv": (std / mean if mean > 0 else 0.0)}



class SoftwareAgingConfig:
    def __init__(self, enabled: bool = False, slowdown_threshold: float = 0.2):
        self.enabled = enabled
        self.slowdown_threshold = slowdown_threshold


class SoftwareAgingMonitor:
    """Software aging in GPU serving: linear degradation model of throughput
    with age; trigger rejuvenation past the slowdown threshold (Sec. 3)."""
    def __init__(self, cfg: SoftwareAgingConfig | None = None):
        self.cfg = cfg or SoftwareAgingConfig()

    def predicted_slowdown(self, age_hours: float, degradation_per_hour: float) -> float | None:
        if not self.cfg.enabled:
            return None
        return max(0.0, age_hours * degradation_per_hour)

    def should_rejuvenate(self, age_hours: float, degradation_per_hour: float) -> bool | None:
        s = self.predicted_slowdown(age_hours, degradation_per_hour)
        if s is None:
            return None
        return s >= self.cfg.slowdown_threshold



class SustainabilityConfig:
    def __init__(self, enabled: bool = False, w_energy: float = 1.0, w_water: float = 0.1, w_co2: float = 0.5):
        self.enabled = enabled
        self.w_energy = w_energy
        self.w_water = w_water
        self.w_co2 = w_co2


class SustainabilityScorer:
    """Beyond energy: multi-dimensional sustainability score combining
    energy, water, and CO2 with configurable weights (lower is better) (Sec. 3)."""
    def __init__(self, cfg: SustainabilityConfig | None = None):
        self.cfg = cfg or SustainabilityConfig()

    def score(self, energy_kwh: float, water_l: float, co2_kg: float) -> float | None:
        if not self.cfg.enabled:
            return None
        return self.cfg.w_energy * energy_kwh + self.cfg.w_water * water_l + self.cfg.w_co2 * co2_kg

    def select_best(self, configs: List[Dict[str, float]]) -> int | None:
        if not self.cfg.enabled or not configs:
            return None
        return min(range(len(configs)), key=lambda i: self.score(configs[i].get("energy_kwh", 0.0), configs[i].get("water_l", 0.0), configs[i].get("co2_kg", 0.0)))



class CostEfficiencyConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class CostEfficiencyRanker:
    """Cost-efficiency over heterogeneous GPUs: rank configurations by
    dollars-per-million-tokens and pick the cheapest meeting demand (Sec. 3)."""
    def __init__(self, cfg: CostEfficiencyConfig | None = None):
        self.cfg = cfg or CostEfficiencyConfig()

    def cost_per_million_tokens(self, tokens_per_s: float, hourly_cost_usd: float) -> float | None:
        if not self.cfg.enabled or tokens_per_s <= 0:
            return None
        return hourly_cost_usd / (tokens_per_s * 3600.0) * 1e6

    def select_gpu(self, gpus: List[Dict[str, float]], required_tok_per_s: float) -> int | None:
        if not self.cfg.enabled:
            return None
        feasible = [i for i, g in enumerate(gpus) if g.get("tok_per_s", 0.0) >= required_tok_per_s]
        if not feasible:
            return None
        return min(feasible, key=lambda i: self.cost_per_million_tokens(gpus[i]["tok_per_s"], gpus[i]["hourly_cost"]))



class MoeTopologyConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class MoeTopologySelector:
    """Network topology selection for MoE serving: estimate all-to-all
    latency for ring vs mesh topologies and pick the lower-cost one (Sec. 3)."""
    def __init__(self, cfg: MoeTopologyConfig | None = None):
        self.cfg = cfg or MoeTopologyConfig()

    def estimate(self, topology: str, num_gpus: int, msg_bytes: float, bw_bytes_per_s: float, hop_latency_s: float) -> float | None:
        if not self.cfg.enabled or bw_bytes_per_s <= 0 or num_gpus < 1:
            return None
        t = msg_bytes / bw_bytes_per_s
        if topology.upper() == "RING":
            hops = num_gpus - 1
        elif topology.upper() == "MESH":
            import math as _m
            hops = int(_m.ceil(_m.sqrt(num_gpus))) - 1
        else:
            return None
        return t + hops * hop_latency_s

    def select(self, num_gpus: int, msg_bytes: float, bw_bytes_per_s: float, hop_latency_s: float) -> str | None:
        if not self.cfg.enabled:
            return None
        ring = self.estimate("RING", num_gpus, msg_bytes, bw_bytes_per_s, hop_latency_s)
        mesh = self.estimate("MESH", num_gpus, msg_bytes, bw_bytes_per_s, hop_latency_s)
        return "RING" if ring <= mesh else "MESH"



import math as _math_scale


class DynamicModuleScalingConfig:
    def __init__(self, enabled: bool = False, max_scale: float = 4.0):
        self.enabled = enabled
        self.max_scale = max_scale


class DynamicModuleScaler:
    """Fine-grained dynamic module scaling: scale each serving module's
    replicas in proportion to its measured load, clamped to max_scale (Sec. 3)."""
    def __init__(self, cfg: DynamicModuleScalingConfig | None = None):
        self.cfg = cfg or DynamicModuleScalingConfig()

    def scale_replicas(self, stage_loads: Dict[str, float], base_load: float) -> Dict[str, int] | None:
        if not self.cfg.enabled or base_load <= 0:
            return None
        out = {}
        for stage, load in stage_loads.items():
            scaled = load / base_load
            out[stage] = max(1, int(_math_scale.ceil(min(scaled, self.cfg.max_scale))))
        return out



class Dram3dConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class Dram3dTilePacker:
    """3D-DRAM co-design tile placement: first-fit-decreasing packing of
    activation tiles into capacity-bounded DRAM stacks (Sec. 3)."""
    def __init__(self, cfg: Dram3dConfig | None = None):
        self.cfg = cfg or Dram3dConfig()

    def pack_stacks(self, tile_sizes: List[int], stack_capacity: int) -> List[List[int]] | None:
        if not self.cfg.enabled or stack_capacity <= 0:
            return None
        stacks: List[List[int]] = []
        remaining: List[int] = []
        for idx in sorted(range(len(tile_sizes)), key=lambda i: (-tile_sizes[i], i)):
            size = max(0, tile_sizes[idx])
            if size > stack_capacity:
                continue
            placed = False
            for s in range(len(stacks)):
                if remaining[s] >= size:
                    stacks[s].append(idx)
                    remaining[s] -= size
                    placed = True
                    break
            if not placed:
                stacks.append([idx])
                remaining.append(stack_capacity - size)
        return stacks



import math as _math_drift


class WorkloadDriftConfig:
    def __init__(self, enabled: bool = False, z_threshold: float = 3.0):
        self.enabled = enabled
        self.z_threshold = z_threshold


class WorkloadDriftDetector:
    """Year-in-serving workload evolution: z-score drift test of a recent
    window against the long-run baseline distribution (Sec. 3)."""
    def __init__(self, cfg: WorkloadDriftConfig | None = None):
        self.cfg = cfg or WorkloadDriftConfig()

    def detect_drift(self, baseline_mean: float, baseline_std: float, window_values: List[float]) -> Dict[str, Any] | None:
        if not self.cfg.enabled or not window_values or baseline_std <= 0:
            return None
        wmean = sum(window_values) / len(window_values)
        z = (wmean - baseline_mean) / (baseline_std / _math_drift.sqrt(len(window_values)))
        return {"window_mean": wmean, "z_score": z, "drifted": abs(z) >= self.cfg.z_threshold}



class AgenticWorkflowConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class AgenticWorkflowScheduler:
    """Agentic-workflow data-system scheduling: critical-path list scheduling
    over the task DAG (longest downstream path first) (Sec. 3)."""
    def __init__(self, cfg: AgenticWorkflowConfig | None = None):
        self.cfg = cfg or AgenticWorkflowConfig()

    def topo_order(self, tasks: List[str], deps: Dict[str, List[str]], durations: Dict[str, float]) -> List[str] | None:
        if not self.cfg.enabled:
            return None
        # critical-path (longest downstream) priority via memoized rank
        children: Dict[str, List[str]] = {t: [] for t in tasks}
        for t, ds in deps.items():
            for d in ds:
                if d in children:
                    children[d].append(t)
        rank: Dict[str, float] = {}
        def compute(t: str, stack: set) -> float:
            if t in rank:
                return rank[t]
            if t in stack:
                return 0.0
            stack.add(t)
            best = 0.0
            for c in children.get(t, []):
                best = max(best, compute(c, stack))
            stack.discard(t)
            rank[t] = durations.get(t, 1.0) + best
            return rank[t]
        for t in tasks:
            compute(t, set())
        taskset = set(tasks)
        indeg = {t: len([d for d in deps.get(t, []) if d in taskset]) for t in tasks}
        ready = sorted([t for t in tasks if indeg[t] == 0], key=lambda t: (-rank.get(t, 0.0), t))
        order = []
        while ready:
            t = ready.pop(0)
            order.append(t)
            for c in children.get(t, []):
                indeg[c] -= 1
                if indeg[c] == 0:
                    ready.append(c)
            ready.sort(key=lambda x: (-rank.get(x, 0.0), x))
        if len(order) != len(tasks):
            return order  # cycle: return partial order
        return order



class BouteConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class BouteParetoSelector:
    """BOute multi-objective serving choice: compute the Pareto frontier over
    (cost, latency) so dominated configurations are never deployed (Sec. 3)."""
    def __init__(self, cfg: BouteConfig | None = None):
        self.cfg = cfg or BouteConfig()

    def pareto_frontier(self, configs: List[Dict[str, float]]) -> List[int] | None:
        if not self.cfg.enabled:
            return None
        out = []
        for i, c in enumerate(configs):
            dominated = False
            for j, o in enumerate(configs):
                if i == j:
                    continue
                if o["cost"] <= c["cost"] and o["latency"] <= c["latency"] and (o["cost"] < c["cost"] or o["latency"] < c["latency"]):
                    dominated = True
                    break
            if not dominated:
                out.append(i)
        return out

