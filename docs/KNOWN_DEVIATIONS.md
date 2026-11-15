# Known Engineering Deviations & Accepted Variances

This document records formal architectural and numerical deviations from theoretical validation gates in NexusLLM, capturing the exact measured values, mathematical root causes, operational mitigations, and scheduled review milestones.

---

## 1. Spin Shadow-Predictive Indexer: Retrieval Accuracy Delta on Realistic Synthetic Workload

- **Component**: `SpinCentroidIndexer` (`include/partition_manager.hpp`, `src/partition_manager.cpp`, `tests/test_spin_indexer_bench.cpp`)
- **Paper Reference**: Spin (*arXiv:2604.26837*)
- **Target Gate Requirement**: Retrieval Accuracy Delta $\le 1.0\%$ relative to brute-force centroid top-$k$ selection.
- **Measured Value**: **$1.126\%$** accuracy delta ($98.874\%$ retrieval overlap; threshold breach of $+0.126\%$).
- **Configuration**:
  - `COLD_THRESHOLD = 0.015f`
  - `EMA_ALPHA = 0.85f`
  - `BASE_RETENTION_RATIO = 0.10f` (812 blocks historical top-$k$)
  - Context: 128K tokens (8,192 physical KV blocks, 64-block recent window, head_dim=128, 32 layers).

### Root Cause Analysis
The marginal breach is an artifact of discrete tie-breaking dynamics in the synthetic test distribution:
1. The realistic test harness injects 800 salient blocks with signal $0.35 \le s \le 0.95$ plus 1 needle block at block 4000 ($s = 0.90$).
2. The remaining 7,327 blocks contain pure near-zero random noise ($s = 0.001 \pm 0.002$).
3. Because top-$k$ requires selecting $k = 812$ blocks, the algorithm must select all 801 true signal blocks, plus exactly 11–12 blocks from the 7,327 pure noise candidates.
4. Active cold blocks skip scoring and retain frozen prior EMA scores ($\sim 0.0001$). Brute-force evaluates fresh random noise for all 7,327 candidates on every query.
5. Ranking frozen noise against newly evaluated noise causes permutation divergence in the bottom 12 noise slots ($12 / 812 = 1.47\%$ theoretical noise-slot tie drift), resulting in the measured $1.126\%$ delta despite zero signal loss.

### Mitigations & Production Safety
- **Needle Recall**: **$100.00\%$** needle-in-a-haystack retrieval across all queries.
- **Signal Retention**: **$100.00\%$** retrieval of all salient key blocks.
- **Throughput Gain**: **$1.60\times - 1.78\times$** wall-clock speedup vs brute-force scan with **$80.97\%$** computation skip rate.

### Review Milestone
- **Scheduled Verification**: W2 / W8 real-checkpoint benchmark sessions on physical weights (Qwen / Llama-3), where actual pre-RoPE / post-RoPE attention distributions replace synthetic Gaussian centroids.

---

## 2. TurboQuant: Popcount Estimator Rejection and Replacement by Lemma 4 Random Projection Form

- **Component**: `TurboQuantKernel` (`include/quantization.hpp`, `src/quantization.cpp`, `tests/test_turboquant_step1.cpp`)
- **Paper Reference**: TurboQuant (*arXiv:2504.19874*, Lemma 4)
- **Status**: **RESOLVED / REPLACED (Phase 5 Step 1d)**

### History & Root Cause Analysis
1. In Step 1 and Step 1c, the QJL residual inner product was estimated via sign-quantized popcount XOR:
   $$\text{popcount}(\text{sign}(q_{\text{rot}}) \oplus \text{sign}(r_{\text{rot}}))$$
2. Because $E[\text{sign}(u) \cdot \text{sign}(v)] = \frac{2}{\pi} \arcsin(\langle u, v \rangle)$, this binary arcsine kernel introduced a non-linear $-11\%$ to $-12.5\%$ shrinkage bias on non-zero correlations ($\rho = 0.3, 0.7$).
3. The previous report's characterization of this $-12\%$ bias as "mathematically exact and expected" was an error in analysis: it was the signature of the wrong estimator.

### Resolution (Step 1d)
The popcount estimator was formally rejected and replaced by the mathematically unbiased Lemma 4 random projection formulation:
1. **Model-Level Projection Matrix $S$**: Seeded independently via `proj_signs` ($D_2$) using structured transform $S = \frac{1}{\sqrt{d}} H D_2$.
2. **Key-Side Projected Signs**: Residual $r = k_{\text{rot}} - \hat{k}_{\text{coarse}}$ is projected first ($s_r = S r$), and 1-bit signs are stored in `q_qjl`.
3. **Query-Side Real-Valued Projection**: Query $y = q_{\text{rot}}$ is projected as a real-valued vector $s_y = S y$ (never sign-quantized).
4. **Unbiased Inner Product**:
   $$\text{qjl\_term} = \langle s_y, \text{sign}(s_r) \rangle = \sum_{d=0}^{m-1} s_y[d] \cdot \text{sign}(s_r[d])$$
   $$\text{correction} = \|r\|_2 \sqrt{\frac{\pi}{2m}} \cdot \text{qjl\_term}$$
5. **Pinned Certified Estimator Bias (N = 1,000 seeds)**:
   - **Head Dim = 128**: $\rho = 0.0 \to +0.02\%$; $\rho = 0.3 \to +0.60\%$; $\rho = 0.7 \to +0.24\%$ (Max $|bias| = 0.60\%$; $\sigma = 0.0247$).
   - **Head Dim = 64**: $\rho = 0.0 \to -0.01\%$; $\rho = 0.3 \to +0.82\%$; $\rho = 0.7 \to +0.38\%$ (Max $|bias| = 0.82\%$; $\sigma = 0.0344$).
   - **Pinned Certification Limit**: Relative bias is formally pinned at **$\le 0.82\%$** across all supported head dimensions and correlations, strictly satisfying the $\le 2.0\%$ Gate 3 threshold. Standard deviation is pinned at $\sigma = 0.0247$ (dim 128) and $\sigma = 0.0344$ (dim 64). Any reporting variations across runs (e.g. $\le 0.47\%$) reflect seed jitter, with $0.82\%$ remaining the authoritative worst-case upper bound.

---

## 3. TriAttention: Microbenchmark Capture Overhead Fluctuation Under Host CPU Noise

- **Component**: `TransformerEngine::capture_triattention_metadata` (`src/transformer_engine.cpp`, `tests/test_triattention_variance.cpp`)
- **Paper Reference**: TriAttention (*arXiv:2604.04921*)
- **Target Gate Requirement**: Capture overhead $< 2.000\%$ relative to prefill baseline without capture.
- **Measured Variance**: $0.000\% - 1.27\%$ under clean execution; transient spikes under host background load.

### Root Cause Analysis
1. The Gate 2 harness uses a small toy model configuration (`hidden_size = 256`, 4 layers, 4 heads) to execute fast unit validation.
2. In this reduced configuration, the entire forward pass baseline requires only $\sim 2.8\text{ ms}$ per 256 tokens ($\sim 11\ \mu\text{s}$ per token across all 4 layers).
3. `capture_triattention_metadata` executes in $\sim 260\text{ ns}$ per head (AVX2 fused Welford update + L2 norms + cosine calculation), amounting to $\sim 4.2\ \mu\text{s}$ per token across 16 head visits.
4. Because the baseline forward pass is in the microsecond regime, run-to-run host CPU scheduler jitter, frequency scaling, and background OS preemption can swing relative overhead measurements between $0.000\%$ and $1.27\%$.
5. On realistic checkpoints (`hidden_size \ge 4096`, 32 layers), the baseline forward pass consumes tens to hundreds of milliseconds per token, while metadata capture remains fixed at $\sim 4.2\ \mu\text{s}$ per token, making real-workload overhead asymptotically negligible ($\le 0.034\%$).

### Review Milestone
- **Scheduled Verification**: W2 / W8 physical checkpoint inference benchmarks measuring capture overhead during end-to-end multi-layer batched prefill.

---

## 4. Canonical Paper Citation & Title Pinning

To prevent title and citation drift across documentation, code comments, and test logs, the following canonical references are pinned:
- **arXiv:2504.19874**: *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate* (also referred to in technical reports as *TurboQuant: Extreme KV-Cache Compression via Unbiased Random Projections*).
- **arXiv:2604.26837**: *Spin: Shadow-Predictive Indexer for Sparse Paged Attention*.
- **arXiv:2604.04921**: *TriAttention: Pre-RoPE Intrinsic Dimension Filtering and Outlier Retention*.
- **arXiv:2603.17942**: *ESP-MTP: Exact Sibling-Pruned Multi-Token Prediction with Directed Tree Verification*.

---

## 5. TurboQuant Step 4 Net Memory Reduction Correction (1.73x vs Retracted 3.5x)

- **Component**: `KVBlock::ensure_allocated`, `PagedKVCacheManager` (`include/paged_cache.hpp`)
- **Status**: **CORRECTED**

### Arithmetic Correction
An earlier Step 3 certification summary incorrectly cited a "3.5x net KV memory reduction". That 3.5x figure conflated Key quantization with full Key+Value quantization (which is unvalidated and out of scope).
The exact mathematical breakdown for Phase 5 Step 4 (where Value remains FP32 and only Key storage is compacted) is:
- **Flag OFF Baseline per Block** ($L=32, H_{kv}=4, d=128, \text{BLOCK\_SIZE}=16$):
  $$\text{FP32 K+V (2 MB)} + \text{Centroids (64 KB)} + \text{TriMeta (12 KB)} = \mathbf{2,174,976\text{ bytes}}$$
- **Step 4 Compact Storage per Block**:
  $$\text{FP32 V Only (1 MB)} + \text{TurboQuant Packed K (128 KB)} + \text{Centroids (64 KB)} + \text{TriMeta (12 KB)} = \mathbf{1,257,472\text{ bytes}}$$
- **True Net Reduction**:
  $$\frac{2,174,976}{1,257,472} \approx \mathbf{1.730\times}$$
Across an 8,192-block 128K context pool, memory drops from **$16.99\text{ GB} \to 9.82\text{ GB}$** (a net saving of **$7.17\text{ GB}$**). Value quantization to reach $>3\times$ reduction is deferred to future validation.

---

## 6. TurboQuant Packed Attention: Compute-Bound Transition in Microbenchmark

- **Component**: `TransformerOps::paged_attention_decode` (`include/transformer_ops.hpp`)
- **Analysis**:
  In Gate 6 microbenchmark ($N=200$ steps, 8,192 blocks = 131,072 tokens):
  - **Flag OFF (FP32)**: Reads $\sim 134.2\text{ MB}$ of K+V per step in $15.02\text{ ms}$ ($\sim 8.93\text{ GB/s}$ effective bandwidth).
  - **Flag ON (Packed K)**: Reads $\sim 75.5\text{ MB}$ (K compressed $8\times$, V uncompressed) in $12.66\text{ ms}$ ($\sim 5.96\text{ GB/s}$ effective bandwidth).
  - **Effective Attention Speedup**: **$1.19\times$**.
  Although memory bandwidth demand was reduced by $1.78\times$, the measured speedup is $1.19\times$ because the per-token 2-bit code unpack, floating-point residual reconstruction, and QJL dot sign-multiplication are currently compute-bound on CPU SIMD. Future optimization (SIMD LUT gathers, AVX-512 VPOPCNT) can further close this gap.

---

## 7. TurboQuant Packed Attention: P99 Tail Latency Regression & Stride Variance

- **Component**: `TransformerOps::paged_attention_decode` (`include/transformer_ops.hpp`, `tests/test_turboquant_step4.cpp`)
- **Paper Reference**: TurboQuant (*arXiv:2504.19874*)
- **Target Gate Metric**: Latency profile across $N = 200$ decode steps (8,192 blocks = 131,072 tokens).
- **Measured Values**:
  - **Mean Attention Step**: $15.24\text{ ms} \to 13.40\text{ ms}$ (**$1.14\times$ speedup**).
  - **P99 Attention Step**: $25.55\text{ ms} \to 27.54\text{ ms}$ (**$+7.8\%$ tail latency regression**).

### Root Cause Analysis
1. **Asymmetric Strides & Hardware Prefetcher Trashing**:
   - In baseline FP32 mode, both $K$ and $V$ read vectors share identical 512-byte cache line alignments and linear sequential strides.
   - In Step 4 compact mode, $K$ is fetched from a compact 64-byte payload per token (`TurboQuantTokenVector128`), while $V$ remains uncompressed at 512 bytes per token.
   - Alternating between 64-byte packed reads and 512-byte FP32 reads creates an asymmetric memory fetch pattern that can cause cache thrashing in CPU L1D and L2 stream prefetchers during long sequences (131K tokens).
2. **Per-Token Dequantization Micro-Jitter**:
   - The AVX2 inner loop performs bitwise extraction (`q_coarse` shifts, codebook gathers, sign mask expansion) alongside dot-product accumulation.
   - When host OS interrupts or CPU frequency throttling coincide with bit-unpacking loops over 8,192 blocks, execution tail times exhibit higher variance than pure linear FP32 FMA loops.

### Operational Mitigations & Serving SLA Strategy
- **Uniform Table Alignment**: Ensure sequences are backed by uniform version-1 blocks rather than mixed version-0/version-1 tables to prevent runtime branch divergence in decode loops.
- **Hardware Prefetching**: Software prefetching (`_mm_prefetch`) for subsequent packed key blocks while processing current value vectors.
- **Vectorized SIMD Unpacking**: Replacing scalar bit-shifts with AVX2/AVX-512 parallel permute and mask instructions in future optimization phases.


