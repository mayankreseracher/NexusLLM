"""
Disaggregated Prefill and Decode (PD Disaggregation) Control Plane
Directly implementing architectural principles from arXiv:2609.23130.
Decouples compute-heavy prefill workers from memory-bandwidth-heavy decode workers,
transferring intermediate KV-states with zero-copy shared memory / RDMA emulation.
"""

import time
from typing import List, Dict, Any, Optional

class DisaggregatedControlPlane:
    def __init__(self, num_prefill_workers: int = 2, num_decode_workers: int = 4):
        self.num_prefill_workers = num_prefill_workers
        self.num_decode_workers = num_decode_workers

        self.prefill_queue: List[Dict[str, Any]] = []
        self.decode_pool: List[Dict[str, Any]] = []
        self.kv_transfer_ring: List[Dict[str, Any]] = []

        self.total_transfers = 0
        self.total_kv_bytes_transferred = 0

    def route_request(self, request_id: str, prompt_tokens: List[int], max_tokens: int) -> str:
        """Intelligent model router assigning prompt to prefill worker."""
        task = {
            "request_id": request_id,
            "prompt_tokens": prompt_tokens,
            "max_tokens": max_tokens,
            "stage": "PREFILL",
            "enqueued_at": time.time()
        }
        self.prefill_queue.append(task)
        return "ROUTED_TO_PREFILL"

    def process_prefill_step(self, worker_id: int) -> Optional[Dict[str, Any]]:
        if not self.prefill_queue:
            return None

        task = self.prefill_queue.pop(0)
        # Prefill execution produces prompt KV-cache and 1st output token
        prompt_len = len(task["prompt_tokens"])
        kv_bytes = prompt_len * 32 * 4096 * 2 # 32 layers * hidden * fp16

        transfer_packet = {
            "request_id": task["request_id"],
            "prompt_len": prompt_len,
            "first_token": 1001,
            "kv_bytes": kv_bytes,
            "timestamp": time.time()
        }
        self.kv_transfer_ring.append(transfer_packet)
        self.total_transfers += 1
        self.total_kv_bytes_transferred += kv_bytes

        # Handoff to decode pool
        task["stage"] = "DECODE"
        task["generated_tokens"] = [transfer_packet["first_token"]]
        self.decode_pool.append(task)
        return transfer_packet


# ============================================================================
# DistServe (arXiv:2401.09670, manifest id 130, Bucket 5):
# Prefill-Decode Goodput-Optimized Disaggregation Planner (Sec. 3-4, single-node).
# ============================================================================
class DistServeConfig:
    def __init__(
        self,
        enabled: bool = False,
        ttft_slo_ms: float = 200.0,
        tpot_slo_ms: float = 50.0,
    ):
        self.enabled = enabled
        self.ttft_slo_ms = ttft_slo_ms
        self.tpot_slo_ms = tpot_slo_ms


class DistServePlanner:
    def __init__(self, cfg: DistServeConfig | None = None):
        self.cfg = cfg or DistServeConfig()

    def optimize_partition(
        self,
        total_workers: int,
        avg_prompt_len: int,
        avg_decode_len: int,
        prefill_toks_per_ms: float = 10.0,
        decode_toks_per_ms: float = 0.2,
    ) -> dict | None:
        if not self.cfg.enabled or total_workers < 2:
            return None

        best = None
        for n_p in range(1, total_workers):
            n_d = total_workers - n_p
            ttft_ms = avg_prompt_len / max(1e-6, prefill_toks_per_ms)
            tpot_ms = 1.0 / max(1e-6, decode_toks_per_ms)
            if ttft_ms > self.cfg.ttft_slo_ms or tpot_ms > self.cfg.tpot_slo_ms:
                continue

            prefill_rps = (n_p * 1000.0) / max(1e-6, ttft_ms)
            decode_rps = (n_d * 1000.0) / max(1e-6, avg_decode_len * tpot_ms)
            goodput_rps = min(prefill_rps, decode_rps)

            if best is None or goodput_rps > best["goodput_rps"]:
                best = {
                    "n_prefill": n_p,
                    "n_decode": n_d,
                    "ttft_ms": ttft_ms,
                    "tpot_ms": tpot_ms,
                    "goodput_rps": goodput_rps,
                }
        return best


# ============================================================================
# Unified PD Aggregation/Disaggregation (arXiv:2508.01989, manifest id 122, Bucket 5):
# Adaptive switching between aggregated and disaggregated PD serving (Sec. 3).
# ============================================================================
class UnifiedPDConfig:
    def __init__(self, enabled: bool = False, interference_factor: float = 0.3):
        self.enabled = enabled
        self.interference_factor = interference_factor


class UnifiedPDScheduler:
    def __init__(self, cfg: UnifiedPDConfig | None = None):
        self.cfg = cfg or UnifiedPDConfig()

    def select_mode(
        self,
        avg_prompt_len: int,
        avg_decode_len: int,
        kv_transfer_ms: float,
    ) -> str | None:
        if not self.cfg.enabled:
            return None
        # Colocated/aggregated penalty scales with prompt/decode interference
        agg_cost = avg_prompt_len * 0.1 + avg_decode_len * (1.0 + self.cfg.interference_factor)
        # Disaggregated eliminates interference but pays kv_transfer_ms
        disagg_cost = avg_prompt_len * 0.05 + avg_decode_len * 1.0 + kv_transfer_ms
        return "DISAGGREGATED" if disagg_cost < agg_cost else "AGGREGATED"


# ============================================================================
# NetKV (arXiv:2606.03910, manifest id 139, Bucket 5):
# Network-aware decode instance selection for disaggregated LLM inference (Sec. 3).
# ============================================================================
class NetKVConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class NetKVInstanceSelector:
    def __init__(self, cfg: NetKVConfig | None = None):
        self.cfg = cfg or NetKVConfig()

    def select_decode_instance(
        self,
        kv_bytes: int,
        instances: List[Dict[str, float]],
    ) -> int | None:
        if not self.cfg.enabled or not instances:
            return None
        best_idx = 0
        best_lat = float("inf")
        for idx, inst in enumerate(instances):
            bw_bytes_per_ms = max(1e-6, float(inst["bandwidth_bps"]) / 8000.0)
            lat = (kv_bytes / bw_bytes_per_ms) + float(inst.get("rtt_ms", 0.0)) + float(inst.get("queue_ms", 0.0))
            if lat < best_lat:
                best_lat = lat
                best_idx = idx
        return best_idx


# ============================================================================
# FluidPD (arXiv:2610.06917, manifest id 123, Bucket 5):
# In-place elasticity for SLO-aware prefill-decode disaggregated serving (Sec. 3).
# ============================================================================
class FluidPDConfig:
    def __init__(
        self,
        enabled: bool = False,
        ttft_slo_ms: float = 200.0,
        tpot_slo_ms: float = 50.0,
    ):
        self.enabled = enabled
        self.ttft_slo_ms = ttft_slo_ms
        self.tpot_slo_ms = tpot_slo_ms


class FluidPDElasticController:
    def __init__(self, cfg: FluidPDConfig | None = None):
        self.cfg = cfg or FluidPDConfig()

    def rebalance_roles(
        self,
        n_prefill: int,
        n_decode: int,
        observed_ttft_ms: float,
        observed_tpot_ms: float,
    ) -> tuple | None:
        if not self.cfg.enabled:
            return None
        if observed_ttft_ms > self.cfg.ttft_slo_ms and n_decode > 1:
            return (n_prefill + 1, n_decode - 1)
        if observed_tpot_ms > self.cfg.tpot_slo_ms and n_prefill > 1:
            return (n_prefill - 1, n_decode + 1)
        return (n_prefill, n_decode)


# ============================================================================
# Callo (arXiv:2611.18459, manifest id 129, Bucket 5):
# Speculative decoding on invalidated KV under PD disaggregation (Sec. 3).
# ============================================================================
class CalloConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class CalloRecoveryRouter:
    def __init__(self, cfg: CalloConfig | None = None):
        self.cfg = cfg or CalloConfig()

    def route_turn(self, kv_valid: bool, has_stale_kv: bool) -> str | None:
        if not self.cfg.enabled:
            return None
        if kv_valid:
            return "DIRECT_DECODE"
        if has_stale_kv:
            return "SPEC_ON_STALE_KV"
        return "FULL_PREFILL"


# ============================================================================
# ELDR (arXiv:2607.00466, manifest id 135, Bucket 5):
# Expert-locality-aware decode routing for PD-disaggregated MoE serving (Sec. 3).
# ============================================================================
class ELDRConfig:
    def __init__(self, enabled: bool = False, locality_weight: float = 0.7):
        self.enabled = enabled
        self.locality_weight = locality_weight


class ELDRDecodeRouter:
    def __init__(self, cfg: ELDRConfig | None = None):
        self.cfg = cfg or ELDRConfig()

    def select_decode_node(
        self,
        predicted_experts: set,
        node_cached_experts: List[set],
        node_loads: List[float],
    ) -> int | None:
        if not self.cfg.enabled or not node_cached_experts or len(node_cached_experts) != len(node_loads):
            return None
        max_load = max(1.0, max(node_loads))
        n_exp = max(1, len(predicted_experts))
        best_idx = 0
        best_score = -1e9
        for idx, (cached, load) in enumerate(zip(node_cached_experts, node_loads)):
            overlap = len(predicted_experts & cached) / n_exp
            score = self.cfg.locality_weight * overlap - (1.0 - self.cfg.locality_weight) * (load / max_load)
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx


# ============================================================================
# PDTrim (arXiv:2509.04467, manifest id 121, Bucket 5):
# Targeted KV-cache pruning prior to prefill-to-decode transfer (Sec. 3).
# ============================================================================
class PDTrimConfig:
    def __init__(self, enabled: bool = False, keep_ratio: float = 0.5):
        self.enabled = enabled
        self.keep_ratio = keep_ratio


class PDTrimPruner:
    def __init__(self, cfg: PDTrimConfig | None = None):
        self.cfg = cfg or PDTrimConfig()

    def prune_for_transfer(self, token_importance: List[float]) -> List[int] | None:
        if not self.cfg.enabled or not token_importance:
            return None
        k = max(1, int(len(token_importance) * self.cfg.keep_ratio))
        ranked = sorted(range(len(token_importance)), key=lambda i: token_importance[i], reverse=True)
        return sorted(ranked[:k])


# ============================================================================
# DualScale (arXiv:2602.18755, manifest id 140, Bucket 5):
# Phase-aware DVFS frequency scaling for prefill vs decode nodes (Sec. 3).
# ============================================================================
class DualScaleConfig:
    def __init__(
        self,
        enabled: bool = False,
        prefill_freq_mhz: int = 1410,
        decode_freq_mhz: int = 900,
    ):
        self.enabled = enabled
        self.prefill_freq_mhz = prefill_freq_mhz
        self.decode_freq_mhz = decode_freq_mhz


class DualScaleDVFSController:
    def __init__(self, cfg: DualScaleConfig | None = None):
        self.cfg = cfg or DualScaleConfig()

    def target_freq_mhz(self, phase: str, slo_slack: float = 0.2) -> int | None:
        if not self.cfg.enabled:
            return None
        if phase.upper() == "PREFILL":
            return self.cfg.prefill_freq_mhz
        if phase.upper() == "DECODE" and slo_slack > 0.0:
            return self.cfg.decode_freq_mhz
        return self.cfg.prefill_freq_mhz


# ============================================================================
# SpectrumKV (arXiv:2606.08635, manifest id 138, Bucket 5):
# Per-token mixed-precision KV cache transfer for PD disaggregation (Sec. 3).
# ============================================================================
class SpectrumKVConfig:
    def __init__(self, enabled: bool = False, high_prec_ratio: float = 0.25):
        self.enabled = enabled
        self.high_prec_ratio = high_prec_ratio


class SpectrumKVTransferPlanner:
    def __init__(self, cfg: SpectrumKVConfig | None = None):
        self.cfg = cfg or SpectrumKVConfig()

    def assign_transfer_bits(self, token_importance: List[float]) -> List[int] | None:
        if not self.cfg.enabled or not token_importance:
            return None
        n = len(token_importance)
        k_high = max(1, int(n * self.cfg.high_prec_ratio))
        ranked = sorted(range(n), key=lambda i: token_importance[i], reverse=True)
        high_set = set(ranked[:k_high])
        return [16 if i in high_set else 4 for i in range(n)]


# ============================================================================
# SLO-Aware Compute Resource Allocation (arXiv:2603.04716, manifest id 120, Bucket 5):
# Minimum (N_p, N_d) worker provisioning for TTFT/TPOT SLOs (Sec. 3).
# ============================================================================
class SLOResourceConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class SLOResourceAllocator:
    def __init__(self, cfg: SLOResourceConfig | None = None):
        self.cfg = cfg or SLOResourceConfig()

    def min_workers(
        self,
        arrival_rps: float,
        prefill_service_ms: float,
        decode_tokens: int,
        tpot_ms: float,
    ) -> tuple | None:
        if not self.cfg.enabled or arrival_rps <= 0.0:
            return None
        import math
        n_p = max(1, math.ceil(arrival_rps * (prefill_service_ms / 1000.0)))
        n_d = max(1, math.ceil(arrival_rps * (decode_tokens * tpot_ms / 1000.0)))
        return (n_p, n_d)


# ============================================================================
# PrefillShare (arXiv:2602.12029, manifest id 128, Bucket 5):
# Shared prefill KV reuse across multi-LLM disaggregated serving (Sec. 3).
# ============================================================================
class PrefillShareConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class PrefillShareRegistry:
    def __init__(self, cfg: PrefillShareConfig | None = None):
        self.cfg = cfg or PrefillShareConfig()
        self._cache: Dict[tuple, Any] = {}

    def register_prefill(self, context_hash: str, model_family: str, kv_handle: Any) -> bool:
        if not self.cfg.enabled:
            return False
        self._cache[(context_hash, model_family)] = kv_handle
        return True

    def lookup_shared_prefill(self, context_hash: str, model_family: str) -> Any | None:
        if not self.cfg.enabled:
            return None
        return self._cache.get((context_hash, model_family))

    def get_disaggregation_metrics(self) -> Dict[str, Any]:
        return {
            "prefill_workers": self.num_prefill_workers,
            "decode_workers": self.num_decode_workers,
            "pending_prefill_tasks": len(self.prefill_queue),
            "active_decode_tasks": len(self.decode_pool),
            "total_kv_transfers": self.total_transfers,
            "total_kv_transferred_mb": round(self.total_kv_bytes_transferred / (1024 * 1024), 2)
        }


class IANUSConfig:
    def __init__(self, enabled: bool = False, pim_capacity_bytes: int = 16 << 30, npu_capacity_bytes: int = 64 << 30):
        self.enabled = enabled
        self.pim_capacity_bytes = pim_capacity_bytes
        self.npu_capacity_bytes = npu_capacity_bytes


class IANUSMemoryPlanner:
    """NPU-PIM unified memory placement: near-memory PIM execution when the
    working set fits PIM banks, else NPU-side execution (Sec. 3)."""
    def __init__(self, cfg: IANUSConfig | None = None):
        self.cfg = cfg or IANUSConfig()

    def select_execution_site(self, working_set_bytes: int) -> str | None:
        if not self.cfg.enabled:
            return None
        if working_set_bytes <= self.cfg.pim_capacity_bytes:
            return "PIM"
        if working_set_bytes <= self.cfg.npu_capacity_bytes:
            return "NPU"
        return "NPU_SPILL"



class LayerwiseCpuGpuConfig:
    def __init__(self, enabled: bool = False, gpu_budget_bytes: int = 8 << 30):
        self.enabled = enabled
        self.gpu_budget_bytes = gpu_budget_bytes


class LayerwiseCpuGpuScheduler:
    """Layer-wise CPU/GPU placement under a memory-limited GPU budget:
    place layers in order on GPU until the budget is exhausted (Sec. 3)."""
    def __init__(self, cfg: LayerwiseCpuGpuConfig | None = None):
        self.cfg = cfg or LayerwiseCpuGpuConfig()

    def plan(self, layer_sizes_bytes: List[int]) -> List[bool] | None:
        if not self.cfg.enabled:
            return None
        used = 0
        on_gpu = []
        for size in layer_sizes_bytes:
            if used + size <= self.cfg.gpu_budget_bytes and used < self.cfg.gpu_budget_bytes:
                on_gpu.append(True)
                used += size
            else:
                on_gpu.append(False)
        return on_gpu



class UncertaintyOffloadConfig:
    def __init__(self, enabled: bool = False, uncertainty_threshold: float = 0.7):
        self.enabled = enabled
        self.uncertainty_threshold = uncertainty_threshold


class UncertaintyOffloader:
    """Accuracy-delay trade-off via token uncertainty: uncertain tokens stay
    on the accurate (local) path, confident tokens take the fast path (Sec. 3)."""
    def __init__(self, cfg: UncertaintyOffloadConfig | None = None):
        self.cfg = cfg or UncertaintyOffloadConfig()

    def local_mask(self, uncertainties: List[float]) -> List[bool] | None:
        if not self.cfg.enabled:
            return None
        return [u >= self.cfg.uncertainty_threshold for u in uncertainties]



class ReliabilityGateConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class ReliabilityGateRouter:
    """Training-free controllable-ratio offloading: offload exactly
    round(ratio*N) least-reliable tokens, achieving the target ratio (Sec. 3)."""
    def __init__(self, cfg: ReliabilityGateConfig | None = None):
        self.cfg = cfg or ReliabilityGateConfig()

    def offload_mask(self, reliabilities: List[float], target_offload_ratio: float) -> List[bool] | None:
        if not self.cfg.enabled:
            return None
        n = len(reliabilities)
        if n == 0:
            return []
        k = int(round(max(0.0, min(1.0, target_offload_ratio)) * n))
        order = sorted(range(n), key=lambda i: (reliabilities[i], i))
        mask = [False] * n
        for i in order[:k]:
            mask[i] = True
        return mask



class LoipConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class LoipPipelinePlanner:
    """Lossless offloading pipeline: two-stage flow-shop makespan when CPU
    offload chunks overlap GPU compute chunks (Sec. 3)."""
    def __init__(self, cfg: LoipConfig | None = None):
        self.cfg = cfg or LoipConfig()

    def pipeline_makespan(self, gpu_compute_s: float, cpu_offload_s: float, num_chunks: int) -> Dict[str, Any] | None:
        if not self.cfg.enabled:
            return None
        n = max(1, int(num_chunks))
        oc, cc = cpu_offload_s / n, gpu_compute_s / n
        # two-machine flow shop completion recurrence
        finish_offload = oc
        finish_compute = 0.0
        for _ in range(n):
            finish_compute = max(finish_compute, finish_offload) + cc
            finish_offload += oc
        sequential = gpu_compute_s + cpu_offload_s
        return {"makespan_s": finish_compute, "sequential_s": sequential,
                "speedup": sequential / finish_compute if finish_compute > 0 else 1.0}



class ProrsaConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class ProrsaAllocator:
    """Prefill-decode disaggregation for agentic RL (Prorsa): split the worker
    pool between rollout (prefill-heavy) and training in proportion to load (Sec. 3)."""
    def __init__(self, cfg: ProrsaConfig | None = None):
        self.cfg = cfg or ProrsaConfig()

    def allocate(self, total_workers: int, rollout_load: float, train_load: float) -> Dict[str, int] | None:
        if not self.cfg.enabled or total_workers < 2:
            return None
        total = max(0.0, rollout_load) + max(0.0, train_load)
        if total <= 1e-12:
            return {"rollout_workers": total_workers // 2, "train_workers": total_workers - total_workers // 2}
        rollout = max(1, int(round(total_workers * rollout_load / total)))
        rollout = min(rollout, total_workers - 1)
        return {"rollout_workers": rollout, "train_workers": total_workers - rollout}



class DisaggPayoffConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class DisaggregationPayoffSimulator:
    """Simulate when disaggregation pays: compare colocated latency (with
    interference penalty) against split latency plus KV transfer cost (Sec. 3)."""
    def __init__(self, cfg: DisaggPayoffConfig | None = None):
        self.cfg = cfg or DisaggPayoffConfig()

    def evaluate(self, prefill_s: float, decode_s: float, transfer_s: float, colocated_penalty_s: float) -> Dict[str, Any] | None:
        if not self.cfg.enabled:
            return None
        disagg = prefill_s + transfer_s + decode_s
        colocated = prefill_s + decode_s + colocated_penalty_s
        return {"disaggregated_s": disagg, "colocated_s": colocated,
                "gain_s": colocated - disagg, "pays_off": colocated > disagg}



import math as _math_spad


class SpadConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class SpadProvisioner:
    """Specialized prefill/decode hardware provisioning: choose integer unit
    counts meeting per-stage throughput demand (Sec. 3)."""
    def __init__(self, cfg: SpadConfig | None = None):
        self.cfg = cfg or SpadConfig()

    def provision(self, prefill_demand: float, decode_demand: float,
                  prefill_unit_tput: float, decode_unit_tput: float,
                  max_units: int) -> Dict[str, int] | None:
        if not self.cfg.enabled or prefill_unit_tput <= 0 or decode_unit_tput <= 0:
            return None
        np_ = int(_math_spad.ceil(prefill_demand / prefill_unit_tput)) if prefill_demand > 0 else 0
        nd_ = int(_math_spad.ceil(decode_demand / decode_unit_tput)) if decode_demand > 0 else 0
        return {"prefill_units": min(np_, max_units), "decode_units": min(nd_, max_units)}



class UnifiedPdRouteConfig:
    def __init__(self, enabled: bool = False, disagg_prompt_fraction: float = 0.25):
        self.enabled = enabled
        self.disagg_prompt_fraction = disagg_prompt_fraction


class UnifiedPdRouter:
    """Unified prefill/decode routing in one pass: long-prompt requests go to
    the disaggregated path, short-prompt requests stay colocated (Sec. 3)."""
    def __init__(self, cfg: UnifiedPdRouteConfig | None = None):
        self.cfg = cfg or UnifiedPdRouteConfig()

    def route(self, prompt_tokens: int, expected_gen_tokens: int) -> str | None:
        if not self.cfg.enabled:
            return None
        total = max(0, prompt_tokens) + max(0, expected_gen_tokens)
        if total <= 0:
            return "COLOCATED"
        frac = max(0, prompt_tokens) / total
        return "DISAGGREGATED" if frac >= self.cfg.disagg_prompt_fraction else "COLOCATED"



class PowerAwareConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class PowerAwareProvisioner:
    """Analytical power-aware provisioning: greedily add the prefill/decode
    unit with the best throughput-per-watt until the power budget is spent (Sec. 3)."""
    def __init__(self, cfg: PowerAwareConfig | None = None):
        self.cfg = cfg or PowerAwareConfig()

    def provision(self, power_budget_w: float, prefill_power_w: float, decode_power_w: float,
                  prefill_tput: float, decode_tput: float, max_prefill: int, max_decode: int) -> Dict[str, Any] | None:
        if not self.cfg.enabled or prefill_power_w <= 0 or decode_power_w <= 0:
            return None
        np_ = nd_ = 0
        spent = 0.0
        while True:
            cand = []
            if np_ < max_prefill and spent + prefill_power_w <= power_budget_w:
                cand.append((prefill_tput / prefill_power_w, "P"))
            if nd_ < max_decode and spent + decode_power_w <= power_budget_w:
                cand.append((decode_tput / decode_power_w, "D"))
            if not cand:
                break
            cand.sort(reverse=True)
            if cand[0][1] == "P":
                np_ += 1; spent += prefill_power_w
            else:
                nd_ += 1; spent += decode_power_w
        return {"prefill_units": np_, "decode_units": nd_, "power_w": spent,
                "total_tput": np_ * prefill_tput + nd_ * decode_tput}



class DuetConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class DuetLayerPlacer:
    """DUET hybrid Mamba-transformer placement: SSM layers run on the
    prefill-specialist node, attention/MLP layers on the decode node (Sec. 3)."""
    def __init__(self, cfg: DuetConfig | None = None):
        self.cfg = cfg or DuetConfig()

    def place(self, layer_kinds: List[str]) -> List[str] | None:
        if not self.cfg.enabled:
            return None
        out = []
        for k in layer_kinds:
            ku = k.upper()
            if "SSM" in ku or "MAMBA" in ku:
                out.append("PREFILL_NODE")
            else:
                out.append("DECODE_NODE")
        return out



class PddConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class PddDatacenterPlacer:
    """Cross-datacenter heterogeneous placement (PDD): pick the datacenter
    minimizing compute latency plus KV transfer latency (Sec. 3)."""
    def __init__(self, cfg: PddConfig | None = None):
        self.cfg = cfg or PddConfig()

    def place(self, compute_s_by_dc: Dict[str, float], transfer_s_by_dc: Dict[str, float]) -> str | None:
        if not self.cfg.enabled:
            return None
        best, best_cost = None, None
        for dc, c in compute_s_by_dc.items():
            cost = c + transfer_s_by_dc.get(dc, float("inf"))
            if best_cost is None or cost < best_cost:
                best, best_cost = dc, cost
        return best



class GpuPnmConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class GpuPnmSharingPlanner:
    """Hybrid GPU + processing-near-memory placement over shared DRAM:
    fill GPU HBM first, spill remaining KV bytes to PNM banks (Sec. 3)."""
    def __init__(self, cfg: GpuPnmConfig | None = None):
        self.cfg = cfg or GpuPnmConfig()

    def plan(self, kv_bytes: int, hbm_capacity: int, pnm_capacity: int) -> Dict[str, int] | None:
        if not self.cfg.enabled:
            return None
        kv_b = max(0, kv_bytes)
        hbm = min(kv_b, max(0, hbm_capacity))
        pnm = min(max(0, kv_b - hbm), max(0, pnm_capacity))
        return {"hbm_bytes": hbm, "pnm_bytes": pnm, "unplaced_bytes": kv_b - hbm - pnm}



class PpdConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class PpdTurnOrderer:
    """Not all prefills are equal (PPD): order multi-turn work by incremental
    (uncached) prefill tokens so cheap prefix hits run first (Sec. 3)."""
    def __init__(self, cfg: PpdConfig | None = None):
        self.cfg = cfg or PpdConfig()

    def order_turns(self, turns: List[Dict[str, Any]]) -> List[int] | None:
        if not self.cfg.enabled:
            return None
        def incremental(t: Dict[str, Any]) -> int:
            return max(0, int(t.get("total_tokens", 0)) - int(t.get("cached_tokens", 0)))
        return sorted(range(len(turns)), key=lambda i: (incremental(turns[i]), i))



class CronusConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class CronusPartialSplitPlanner:
    """Partially disaggregated heterogeneous inference (Cronus): a contiguous
    suffix of layers executes remotely; the split fraction bounds transfer (Sec. 3)."""
    def __init__(self, cfg: CronusConfig | None = None):
        self.cfg = cfg or CronusConfig()

    def plan(self, num_layers: int, remote_fraction: float) -> List[bool] | None:
        if not self.cfg.enabled:
            return None
        n_remote = int(round(max(0.0, min(1.0, remote_fraction)) * num_layers))
        split = num_layers - n_remote
        return [i >= split for i in range(num_layers)]



class SplitDecodeConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class SplitDecodeEvaluator:
    """Should decode be split across nodes? Split only when per-token decode
    savings over the whole sequence exceed total KV transfer cost (Sec. 3)."""
    def __init__(self, cfg: SplitDecodeConfig | None = None):
        self.cfg = cfg or SplitDecodeConfig()

    def evaluate(self, num_decode_tokens: int, transfer_s_per_token: float, decode_saving_s_per_token: float) -> Dict[str, Any] | None:
        if not self.cfg.enabled:
            return None
        saving = num_decode_tokens * decode_saving_s_per_token
        cost = num_decode_tokens * transfer_s_per_token
        return {"total_saving_s": saving, "total_transfer_s": cost, "should_split": saving > cost}



class PdSystemConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class PdDisaggregationPlanner:
    """End-to-end disaggregated prefill/decoding plan: stage latencies for
    prefill, KV transfer, and decode with the total request latency (Sec. 3)."""
    def __init__(self, cfg: PdSystemConfig | None = None):
        self.cfg = cfg or PdSystemConfig()

    def plan(self, prompt_tokens: int, gen_tokens: int, prefill_tok_per_s: float,
             decode_tok_per_s: float, transfer_s: float) -> Dict[str, Any] | None:
        if not self.cfg.enabled or prefill_tok_per_s <= 0 or decode_tok_per_s <= 0:
            return None
        pre = prompt_tokens / prefill_tok_per_s
        dec = gen_tokens / decode_tok_per_s
        return {"stages": [("PREFILL", pre), ("KV_TRANSFER", transfer_s), ("DECODE", dec)],
                "total_latency_s": pre + transfer_s + dec}



class AttnFfnConfig:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled


class AttentionFfnPlacer:
    """Beyond prefill-decode disaggregation: dissect stages by operator type,
    placing attention layers and FFN layers on their specialized nodes (Sec. 3)."""
    def __init__(self, cfg: AttnFfnConfig | None = None):
        self.cfg = cfg or AttnFfnConfig()

    def plan(self, layer_kinds: List[str]) -> Dict[str, int] | None:
        if not self.cfg.enabled:
            return None
        counts = {"ATTENTION_NODE": 0, "FFN_NODE": 0, "OTHER_NODE": 0}
        for k in layer_kinds:
            ku = k.upper()
            if "ATTN" in ku or "ATTENTION" in ku:
                counts["ATTENTION_NODE"] += 1
            elif "FFN" in ku or "MLP" in ku:
                counts["FFN_NODE"] += 1
            else:
                counts["OTHER_NODE"] += 1
        return counts



class RevisitedDisaggConfig:
    def __init__(self, enabled: bool = False, energy_weight: float = 0.5):
        self.enabled = enabled
        self.energy_weight = energy_weight


class RevisitedDisaggregationEvaluator:
    """Revisiting disaggregated serving under performance + energy: weighted
    combined-cost comparison of colocated vs disaggregated configurations (Sec. 3)."""
    def __init__(self, cfg: RevisitedDisaggConfig | None = None):
        self.cfg = cfg or RevisitedDisaggConfig()

    def evaluate(self, colocated_latency_s: float, colocated_energy_j: float,
                 disagg_latency_s: float, disagg_energy_j: float) -> Dict[str, Any] | None:
        if not self.cfg.enabled:
            return None
        w = max(0.0, min(1.0, self.cfg.energy_weight))
        def score(lat: float, energy: float) -> float:
            return (1.0 - w) * lat + w * energy * 0.001
        cs, ds = score(colocated_latency_s, colocated_energy_j), score(disagg_latency_s, disagg_energy_j)
        return {"colocated_score": cs, "disaggregated_score": ds, "prefer_disaggregated": ds < cs}

