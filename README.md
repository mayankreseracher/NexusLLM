# NexusLLM: Heterogeneous Memory-Tiered LLM Inference Engine (Research Prototype)

NexusLLM is an experimental LLM inference engine written in **C++20** and **Python 3.12**, featuring native FFI bindings for **Rust** (`nexus-infer`) and **C#/.NET** (`NexusInfer`).

The core research objective of NexusLLM is investigating **Dynamic Host RAM Parameter Tiering** for consumer and edge hardware: keeping inactive transformer layers and Mixture-of-Experts (MoE) parameters in **Host System RAM (Tier 1)** while dynamically streaming the active working set into fast accelerator or pinned memory buffers **(Tier 0)**, alongside **PagedAttention** KV cache management and **Radix Prefix Caching**.

---

## Implementation Status & Roadmap

| Subsystem / Capability | Current Implementation Status | Notes |
| :--- | :--- | :--- |
| **Dynamic Memory Tiering** | **Operational** | Pinned Host RAM (`VirtualAlloc` on Win, `mmap`/THP on Linux, UMA zero-copy on macOS Apple Silicon). |
| **Double-Buffered Overlap (Phase 4)**| **Operational** | Ping-pong layer slots with asynchronous background worker prefetching layer $l+1$ while layer $l$ computes. |
| **Paged KV Cache Management** | **Operational** | Block allocator with on-demand allocation, RAII lease / reference counting, and Radix tree prefix caching. |
| **Memory Partition & Bucketed LRU** | **Operational** | Multi-tenant memory partitions with `RequestBudget` (mandatory/buffering split) and 64-bucket recency decay ring LRU (`NUM_BUCKETS = 64`). |
| **Head-Wise Paging** | **Operational** | Decoupled per-head page views (`HeadWisePage`) eliminating fragmentation across GQA ratios. |
| **Spin Sparse Attention (#1)** | **Operational** | Coarse Key centroid pruning (`SpinCentroidIndexer`, `arXiv:2604.26837`) with `SparsityPartition` & shadow predictive history. |
| **Direct-Access Offloading DAK (#2)**| **Operational** | Hardware TMA async bulk copy from Host DRAM to SMEM (`DakOffloadPlanner`, `arXiv:2604.26074`), skipping HBM with congestion control. |
| **TurboQuant 3-bit KV (#3)** | **Operational** | FWHT + 2-bit PolarQuant + 1-bit QJL Lemma 4 residual estimator (`TurboQuantConfig`, `arXiv:2504.19874`) in `KVBlock`. |
| **SpecAttn Speculative Sparse (#4)** | **Operational** | Verification-guided sparse KV page selection for speculative drafting (`SpecAttnIndexer`, `arXiv:2602.07223`). |
| **Louver Halfspace Search (#5)** | **Operational** | Subspace bounding-ball halfspace range search (`LouverIndexer`, `arXiv:2605.06763`) with exact verification and zero false negatives. |
| **ScoutAttention Overlap (#6)** | **Operational** | CPU-side background layer-ahead KV block pre-scoring (`ScoutScoreTask`, `arXiv:2603.27138`) + 5 ms stale-index recall watchdog. |
| **TriAttention Eviction (#7)** | **Operational** | Pre-RoPE trigonometric norm × center-cosine page scoring (`TriAttentionPageMetadata`, `arXiv:2604.04921`) safe under TurboQuant. |
| **UNIQUE Top-k Sparse (#8)** | **Operational** | Training-free KV-page mean + std-dev offset scoring (`UniqueSparseIndexer`, `arXiv:2605.27740`) + sigmoid soft-masks. |
| **FastMTP Position-Shared (#9)** | **Operational** | Single position-shared MTP head executed recursively via `eh_proj` / hidden+embedding fusion & $\beta^k$ decay (`FastMtpEngine`, `arXiv:2509.18362`). |
| **ESP-MTP Candidate Tree (#10)** | **Operational** | Training-free Embedding-Space Probing mask-token injection, NATS-pruned candidate tree & batched verification (`EspCandidateTree`, `arXiv:2603.17942`). |
| **Hybrid Attention + Gated DeltaNet**| **Operational** | Full transformer forward pass + Qwen3-Next Gated DeltaNet SSM recurrent state (`SsmLayer`, $O(1)$ snapshot/rollback). |
| **Continuous Batching Scheduler**| **Operational** | Sarathi-Serve / Orca interleaved chunked prefill and iteration-level decode loop in C ABI and Python runtime. |
| **Quantization & SIMD Kernels** | **Operational** | Fused GEMV for GGUF `Q4_0`, `Q8_0`, `Q5_K`, `Q6_K`, `MXFP4`, `FP16`, `INT4`, `FP8` via AVX2+FMA and ARM NEON. |
| **Model Formats & Detokenizer** | **Operational** | Zero-copy binary mmap for `.gguf` v2/v3 & `.safetensors`, plus zero-copy `GgufDetokenizer`. |
| **Hardware Backends (Phase 5)** | **Operational & Extensible** | Multi-GPU CUDA enumeration + P2P, Apple Silicon Metal (**M1–M5 Ultra** up to 1.2 TB/s with [CuMetal](https://github.com/Lulzx/cuda-metal)), AMD ROCm/HIP, Intel Arc oneAPI/SYCL, OpenCL, CPU SIMD (AVX2/AVX-512/NEON/SVE/RVV/VSX/LASX). |
| **Model Architectures & `model.management`** | **Operational** | Unified loader + [`model.management`](python/nexus_llm/model_management.py) converter (`.gguf`, `model.safetensors`, `.pt`/`.bin`, `.onnx`) for **Qwen3/3.5/3.6/Qwen4 MoE**, **Kimi K2/K3 (Moonshot MLA+MoE)**, **GLM-4 / GLM-4-MoE**, **MiniMax M1/Text-01**, **DeepSeek-V2/V3**, **Mixtral**, and **Llama**. |
| **MFlashKV NVMe Offload** | **Operational** | 4 KiB sector-aligned NVMe SSD KV-cache offloading (`MFlashKVNvmeTier`) with sparse-attention top-K prefetching. |
| **Unified Self-Optimizing Engine** | **Operational** | Predictive 5–10 token expert streaming, Elastic Tiering (confidence-streak expansion), Zero-Copy Pinned Async DMA (`copy_stream` + GDS probe), and Dual-Stream Compute-Communication Overlap delivering **60%+ VRAM reduction** while outperforming `llama.cpp` end-to-end in one unified runtime. See [Management Architecture Workflow](docs/MANAGEMENT_ARCHITECTURE.md). |
| **258-Mechanism Research Suite** | **Operational** | 145 C++ engines/configs wired into `TransformerEngine::configure_research_suite()` + 113 Python scheduler/PD-disaggregation classes (`258` total across the 200+ manifest papers and extensions). |
| **Distributed PD Disaggregation** | **Single-Node Prototype** | Queue-level decoupling of prefill and decode phases; multi-node RDMA network transport on roadmap. |

---

## Verified Benchmarks vs. `llama.cpp` (14B-A3B MXFP4 MoE Reference on RTX 4060 8 GB)

### A. Unified Self-Optimizing Engine vs. `llama.cpp` (`scripts/compare_llama_nexus.py`, 262 prompt tokens -> EOS, system-personality run)

| Engine | Status | Wall (s) | Load (ms) | VRAM Used | Free VRAM | Decode (tok/s) | Speedup vs `llama.cpp` |
| :--- | :--- |---:|---:| :--- |---:|---:|---:|
| `llama.cpp (-ngl 28, -no-cnv)` | `ok` (639 tok) | 32.68 | 4,716.9 | >6 GiB | <1 GiB | 28.50 | 1.00× |
| **NexusLLM Unified Elastic Engine** | `ok` (570 tok) | **27.44** | **828.1** | **3,262.7 MiB (60.4% saved)** | **4,094.0 MiB** | **32.27** | **1.13× decode · 5.70× load** (`elastic_exp=5`, `pred_hits=126k`, `dma+overlap`) |

### B. 128-Token Sustained Decode Benchmarks (`BENCHMARKS.md`)

| Engine / Mode | VRAM Used | Load (ms) | Decode Median / Peak (tok/s) | vs `llama.cpp` |
| :--- | :--- |---:|---:|---:|
| `llama-completion.exe -ngl 28 -no-cnv` | >6 GiB | 3,235.6 | 15.40 | 1.00× |
| **NexusLLM SAEE (`vram_budget=1112`, 128-tok)** | **1,111.5 MiB (60%+ saved)** | **446.5** | **20.12 / 21.58** | **1.40× peak** (**7.25×** load) |
| **NexusLLM Max-Speed Hybrid (`vram_reserve=448`)** | 6,633.3 MiB | 2,992.3 | **58.51 / 59.65** | **3.87× peak** |

See [BENCHMARKS.md](BENCHMARKS.md), [docs/LLAMA_VS_NEXUS_OUTPUTS.md](docs/LLAMA_VS_NEXUS_OUTPUTS.md), and [docs/MANAGEMENT_ARCHITECTURE.md](docs/MANAGEMENT_ARCHITECTURE.md) for full outputs, diagrams, and reproduction steps.

---

## Management Architecture Workflow

```mermaid
flowchart LR
    M["GGUF / model.safetensors / .pt / .onnx"] --> CONV["model.management Converter<br/>(Role Split + 4 KiB Align + Shard Audit)"]
    CONV --> PLAN[".management Optimization Plan"]
    PLAN --> T0["Tier 0: GPU VRAM<br/>Attn/SSM + Elastic Expert Slab"]
    PLAN --> T1["Tier 1: Host Pinned DMA<br/>32-Slot Ring + mmap Overflow"]
    PLAN --> T2["Tier 2: MFlashKV NVMe<br/>4 KiB Sparse KV Offload"]
    T0 <-->|"Predictive 5-10 Tok Stream<br/>Elastic Streak Expand"| T1
    T1 <-->|"Sparse Prefetch"| T2
```

---

## Architecture & Core Design

```
                       ┌──────────────────────────────────────────────┐
                       │               NexusLLM Engine                │
                       └──────────────────────┬───────────────────────┘
                                              │
              ┌───────────────────────────────┴───────────────────────────────┐
              │                                                               │
┌─────────────▼─────────────┐                                   ┌─────────────▼─────────────┐
│  Tier 0: Active Working   │ ◄─── Zero-Copy UMA (macOS) ───────┤   Tier 1: Host System     │
│       Accelerator Buffer  │                                   │          DRAM             │
│  (Current Layer / Active  │ ◄─── Pinned DMA Stream (Win/Linux)┤ (Full Model Weights,      │
│     MoE Expert Weights)   │                                   │  Inactive Layers/Experts) │
└─────────────┬─────────────┘                                   └─────────────┬─────────────┘
              │                                                               │
              ▼                                                               ▼
   Continuous Iteration-Level                           Universal Model Format Parser
      Scheduling Engine                                (SafeTensors, GGUF, PyTorch, ONNX)
              │
              ▼
   SIMD Vector Compute Kernels
 (ARM NEON / AVX2+FMA / AVX-512)
```

### 1. Dynamic Host RAM Parameter Tiering
- **Concept**: Rather than requiring the entirety of a model's weights to reside statically inside GPU VRAM, NexusLLM stages inactive parameters in **Host System RAM (Tier 1)**. Only the **active working set (Tier 0)** (the currently executing layer or top-k routed experts) is activated.
- **Asynchronous Pipeline**: A background worker thread prefetches upcoming layer parameters into double-buffered working slots to overlap memory transfers with forward pass execution.

### 2. Native Multi-Platform Acceleration
- **macOS (Apple Silicon M1–M5 Ultra)**:
  - **Zero-Copy Unified Memory Architecture (UMA)**: CPU, GPU, and M5 GPU Neural Accelerators share the same physical DRAM pool (up to 512 GB UMA and 1.2 TB/s on M5 Ultra). Inactive parameters transition to active execution with zero memcpy overhead via direct pointer aliasing.
  - **ARM NEON / AMX / Metal 3.2+**: 128-bit vector dot-product acceleration (`vld1q_f32`, `vfmaq_f32`, `vaddvq_f32`) plus MSL 3.2+ compute shaders.
- **Linux (Ubuntu, Debian, RHEL, CentOS, Rocky, Fedora, Arch, Alpine — x86_64, ARM64/Grace, RISC-V, PPC64, LoongArch)**:
  - **Transparent Huge Pages (THP 2MB / 1GB) with `[never]` Guard**: Probes `/sys/kernel/mm/transparent_hugepage/enabled` accurately before issuing `madvise(MADV_HUGEPAGE)` to minimize TLB misses across large weight pools.
  - **Multi-Arch ISA, NUMA & Cgroup Awareness**: Runtime `/proc/cpuinfo` detection (`AVX-512F`, `ARM SVE`, `RISC-V RVV`, `POWER VSX`, `LoongArch LASX`, plus `GH200`/`Grace` NVLink-C2C coherent memory), `/sys/devices/system/node/online` NUMA topology, and cgroup v2/v1 container memory limits.
  - **Asynchronous Kernel Prefetch & Swapper Lockdown**: Employs `madvise(MADV_WILLNEED)` / `MADV_COLD`, `mlock` / `mlock2`, and musl-safe POSIX fallback for Alpine Linux containers.
- **Microsoft Windows (x86_64 NT Kernel)**:
  - Pinned memory allocation through `VirtualAlloc(MEM_COMMIT | MEM_RESERVE)` and `VirtualLock`.
  - AVX2 and FMA 256-bit SIMD matrix-vector kernels (`_mm256_fmadd_ps`).

### 3. Universal Model Loader
- **SafeTensors (`.safetensors`)**: Header deserialization with direct memory-mapped tensor slicing.
- **GGUF / GGML (`.gguf`)**: Binary parser for GGUF v2/v3 metadata, tensor tables, and quantized blocks (`Q4_0`, `Q4_K`, `Q8_0`, `F16`).
- **PyTorch Checkpoints (`.pt`, `.bin`)**: State dict tensor streams.
- **ONNX (`.onnx`)**: Graph node weights and tensor manifests.

### 4. Serving Capabilities
- **Radix Multi-Level Prefix Caching**: Automatically matches and reuses common prompt prefixes (system instructions, few-shot examples, multi-turn history) in $O(1)$ radix tree lookups.
- **Disaggregated Prefill and Decode (PD Pipeline)**: Decouples prefill scheduling from memory-bandwidth-bound decode across distinct execution queues.
- **Bounds-Checked KV Block Allocator**: On-demand allocation with reference counting and atomic cancellation to avoid memory leaks.

### 5. Transformer Forward Execution Pipeline & Speculative Decoding
- **Full Model Forward Loop Orchestration (`llama_eval` architecture)**:
  - **Token Embedding Lookup**: Retrieves dense representations with on-the-fly FP32/FP16/Q4_0/Q8_0 dequantization.
  - **RMSNorm (Root Mean Square Normalization)**: Numerically stable pre- and post-attention normalization (`rms_norm_eps`).
  - **Q, K, V Matrix-Vector GEMV Projections**: Multi-Head Attention (MHA) and Grouped-Query Attention (GQA) head projections via SIMD quantized kernels (`fused_gemv_q4_0`, `fused_gemv_q8_0`, `fused_gemv_fp16`).
  - **Rotary Position Embeddings (RoPE)**: High-precision frequency rotation applied to Query and Key heads across arbitrary context windows.
  - **FlashAttention CPU Tiled Online Softmax ([Dao et al., 2022](https://arxiv.org/abs/2205.14135) / [vLLM](https://arxiv.org/abs/2309.06180) §4.2)**: Cache-tiled attention over physical `KVBlock` pointers with running max $m$, running sum $l$, and accumulator $O$. Operates with $O(1)$ workspace (zero dynamic heap allocations in inner decode loop) and AVX2/NEON fused multiply-accumulate vectorization.
  - **Attention Output Projection & Residual Connection**: Projects multi-head output through $W_o$ and accumulates into residual stream.
  - **SwiGLU Feed-Forward Network**: SiLU-gated up-projection multiplied element-wise and projected down (`w_down(SiLU(w_gate(x)) * w_up(x))`).
  - **Final RMSNorm & LM Head Logits Projection**: Dense matrix-vector projection into vocabulary space.
  - **Sampling**: Temperature-scaled categorical, top-k/top-p, and greedy argmax sampling.
- **Speculative Decoding Verification ([Medusa](https://arxiv.org/abs/2401.10774) / [EAGLE-2](https://arxiv.org/abs/2402.12567) / Multi-Token Prediction)**:
  - Proposes $K$ candidate draft tokens via MTP/Medusa auxiliary heads.
  - Verifies candidate draft chains against target model forward pass; accepts matching tokens sequentially and emits target model correction on first mismatch.
  - Executes $O(1)$ physical KV cache sequence rollback (`rollback_sequence`) on rejection, reclaiming discarded tokens without memory leaks.
- **Continuous Batching Interleaving ([Sarathi-Serve](https://arxiv.org/abs/2308.16369) / Orca)**:
  - Interleaves active single-token decodes with chunked prefill within a single unified iteration token budget, eliminating Time-Between-Tokens (TBT) jitter.
- **Dynamic Asynchronous Layer Prefetching**: Layer $l+1$ weights are proactively transferred into Tier 0 working buffers while layer $l$ is executing via alternating double-buffered ping-pong working slots.

### 6. Hardware Accelerator Backends (Phase 5)
NexusLLM features a modular hardware device abstraction (`INexusComputeBackend` and `BackendRegistry`) providing runtime hardware discovery and unified kernel dispatch across all accelerator ecosystems with zero failing backends:
- **NVIDIA CUDA**: Probes CUDA driver dynamically (`nvcuda.dll` / `libcuda.so`), sets up CUDA streams, asynchronous device allocation, Tensor Core GEMV dispatch, or activates the CUDA software emulation bridge on non-NVIDIA hosts.
- **Apple Silicon Metal**: Native Metal 3.2+ on Apple Silicon M-series (M1–M5 Ultra, up to 512 GB UMA & 1.2 TB/s) Unified Memory Architecture with zero-copy DRAM access and M5 GPU Neural Accelerators. Integrates the [CuMetal (Lulzx/cuda-metal)](https://github.com/Lulzx/cuda-metal) cross-platform translation bridge, allowing CUDA kernel code and PTX to transpile directly into Metal Shading Language (MSL) compute pipelines, with UMA zero-copy emulation across Windows and Linux.
- **AMD ROCm / HIP**: Probes AMD HIP runtime (`amdhip64.dll` / `libamdhip64.so`), AMD OpenCL compute runtime (supporting discrete Radeon and integrated RDNA APUs like `gfx1103`), or activates the HIP-CPU emulation bridge.
- **Intel Arc oneAPI / SYCL**: Probes Intel Level Zero (`ze_loader.dll` / `libze_loader.so`), Intel Graphics Compute runtime via OpenCL ICD (for Intel Arc A-Series, Battlemage, and Iris Xe), or activates the Intel oneAPI DPC++ / SYCL USM emulation bridge.
- **Universal OpenCL**: Universal cross-vendor GPU accelerator backend dynamically binding to OpenCL 3.0 (`OpenCL.dll` / `libOpenCL.so.1` / `OpenCL.framework`), providing immediate hardware GPU acceleration on any system without proprietary SDK installations.
- **CPU SIMD Reference Engine**: Highly optimized AVX2+FMA (x86_64) and ARM NEON (AArch64) fused quantized GEMV and PagedAttention kernels.

### 7. Spin Sparse Attention & Memory Partition Architecture
- **Spin Sparse Paged Attention ([arXiv:2604.26837](https://arxiv.org/abs/2604.26837))**:
  - **Coarse Key Centroid Pruning**: Tracks mean Key centroids per block, layer, and KV head (`k_centroid`). During decode, evaluates inner product between Query $Q$ and block centroids, retaining the top-40% historical blocks plus the immediate local window. Prunes 60% of cold blocks with $< 3.1\%$ memory overhead and zero retraining.
  - **Sparsity Partition & Indexer (`SparsityPartition`, `ISparseIndexer`, `SpinCentroidIndexer`)**: Maps coarse-grained sparse block selection into physical page IDs for each query token with adaptive score thresholds.
- **64-Bucket Recency Ring LRU (`BucketedLRUCache`)**:
  - Implements bounded $N=64$ temporal slot decay ring (`current_tick_ % 64`).
  - $O(1)$ amortized access updates via bucket index map; bounded $O(64)$ worst-case victim selection scanning from oldest to newest tick.
- **Dynamic Request Budgeting (`RequestBudget`)**:
  - Enforces strict separation between **mandatory pages** (un-evictable anchor/window tokens) and **buffering pages** (reclaimable under memory pressure).
  - PD scheduler dynamically shrinks or expands buffering pages via `resize_buffering()` based on global HBM/VRAM contention.
- **Two-Level Paged Metadata Specification (`MetadataSegment`, `MetadataPageTable`)**:
  - Prepares architecture for scaling to millions of concurrent KV blocks without flat vector memory blowup, organizing page table entries into 256-entry segments.

### 8. DAK Direct-Access KV Offloading via TMA ([arXiv:2604.26074](https://arxiv.org/abs/2604.26074))
- **HBM Hop Elimination**: Bypasses GPU HBM completely for offloaded KV blocks by streaming directly from Host DRAM (UVA registered) across PCIe into Shared Memory (SMEM) via hardware Tensor Memory Accelerator (TMA) bulk async copies.
- **Warp-Specialized Producer-Consumer Execution**: Warp 0 operates as the dedicated producer issuing TMA bulk transfers and managing `mbarrier` transaction tracking, while Warps 1–7 compute FlashAttention online softmax from SMEM.
- **TMA Multicast via Thread Block Clusters**: Employs spatial `.shared::cluster` broadcasting over the SM cluster Network-on-Chip (NoC), eliminating the $16\times$ PCIe read amplification across sequences sharing prefix blocks.
- **Analytical Per-Op Roofline Planner (`DakOffloadPlanner`)**: Differentiates compute-bound operations (GEMM, ~75% offload) from memory-bandwidth-bound operations (Attention, ~25% offload) based on arithmetic intensity.
- **PCIe Congestion Control (`DakCongestionController`)**: Monitors in-flight TMA byte traffic and applies dynamic backpressure to protect active decode streams from bus saturation.

---

## Research Papers, Resources & Code Reference

All 200 literature manifest papers (plus foundational systems kernels) are implemented and test-verified in `nexus_engine`:

| # | Paper / System | Resource Link | Key Mechanism in NexusLLM | Code Files & Primary Symbols | Verification Suite |
| :- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Spin** | [arXiv:2604.26837](https://arxiv.org/abs/2604.26837) | Page-level Key centroids (`k_centroid`) + shadow predictive history prune 60% of cold KV pages before attention. | [partition_manager.hpp](include/partition_manager.hpp), [paged_cache.hpp](include/paged_cache.hpp), [transformer_ops.hpp](include/transformer_ops.hpp) (`SpinCentroidIndexer`, `SparsityPartition`) | [test_spin_indexer_bench.cpp](tests/test_spin_indexer_bench.cpp) |
| 2 | **DAK** | [arXiv:2604.26074](https://arxiv.org/abs/2604.26074) | TMA async bulk offload from Host DRAM straight to SMEM skipping HBM, with warp specialization & congestion control. | [dak_offload.hpp](include/dak_offload.hpp), [dak_offload.cu](src/dak_offload.cu), [memory_tier.hpp](include/memory_tier.hpp) (`DakTmaDescriptor`, `DakOffloadPlanner`, `DakCongestionController`) | [test_dak_tma_offload.py](tests/test_dak_tma_offload.py) |
| 3 | **TurboQuant** | [arXiv:2504.19874](https://arxiv.org/abs/2504.19874) | 3-bit KV cache quantization (FWHT rotation + 2-bit PolarQuant + 1-bit QJL Lemma 4 unbiased inner-product estimator). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp), [paged_cache.hpp](include/paged_cache.hpp) (`TurboQuantConfig`, `QuantizationKernel`) | [test_turboquant_step1.cpp](tests/test_turboquant_step1.cpp) .. [step4](tests/test_turboquant_step4.cpp) |
| 4 | **SpecAttn** | [arXiv:2602.07223](https://arxiv.org/abs/2602.07223) | Verification-guided sparse KV indexing (`aggregate_page_attention_scores`, EMA page importance, sink+recent preservation). | [spec_attn.hpp](include/spec_attn.hpp), [spec_attn.cpp](src/spec_attn.cpp) (`SpecAttnIndexer`, `SpecAttnConfig`) | [test_spec_attn.cpp](tests/test_spec_attn.cpp) |
| 5 | **Louver** | [arXiv:2605.06763](https://arxiv.org/abs/2605.06763) | Subspace bounding-ball (`(c_{p,s}, R_{p,s})`) halfspace range search $\langle q,k\rangle \ge \tau$ with exact verification & zero false negatives. | [louver.hpp](include/louver.hpp), [louver.cpp](src/louver.cpp) (`LouverIndexer`, `LouverConfig`, `LouverPageBall`) | [test_louver.cpp](tests/test_louver.cpp) |
| 6 | **ScoutAttention** | [arXiv:2603.27138](https://arxiv.org/abs/2603.27138) | Background CPU worker thread scores HBM-resident KV blocks one layer ahead of GPU attention + 5 ms stale recall watchdog. | [memory_tier.hpp](include/memory_tier.hpp), [memory_tier.cpp](src/memory_tier.cpp), [disaggregated_pipeline.hpp](include/disaggregated_pipeline.hpp) (`ScoutScoreTask`, `trigger_scout_recall_if_stale`) | [test_scout_attention.cpp](tests/test_scout_attention.cpp) |
| 7 | **TriAttention** | [arXiv:2604.04921](https://arxiv.org/abs/2604.04921) | Pre-RoPE key norm × center-cosine trigonometric scoring captured before quantization for accurate KV eviction under TurboQuant. | [paged_cache.hpp](include/paged_cache.hpp), [partition_manager.hpp](include/partition_manager.hpp), [transformer_engine.cpp](src/transformer_engine.cpp) (`TriAttentionPageMetadata`, `PreRopeCentroidAccumulator`) | [test_triattention_variance.cpp](tests/test_triattention_variance.cpp) |
| 8 | **UNIQUE** | [arXiv:2605.27740](https://arxiv.org/abs/2605.27740) | Training-free top-$k$ sparse page scoring via $(\langle q,\mu_p\rangle + \alpha\lVert q\odot\sigma_p\rVert_2)/\sqrt{d}$ + sigmoid soft-mask boundary. | [unique_attn.hpp](include/unique_attn.hpp), [unique_attn.cpp](src/unique_attn.cpp), [transformer_engine.cpp](src/transformer_engine.cpp) (`UniqueSparseIndexer`, `UniqueConfig`) | [test_unique_attn.cpp](tests/test_unique_attn.cpp) |
| 9 | **FastMTP** | [arXiv:2509.18362](https://arxiv.org/abs/2509.18362) | Single position-shared MTP head executed recursively (`enorm`/`hnorm`/`eh_proj` fusion, $\beta^k$ decay weighting & verifier head sharing). | [fast_mtp.hpp](include/fast_mtp.hpp), [fast_mtp.cpp](src/fast_mtp.cpp), [model_loader.cpp](src/model_loader.cpp) (`FastMtpEngine`, `FastMtpConfig`, `predict_fast_mtp_draft`) | [test_fast_mtp.cpp](tests/test_fast_mtp.cpp) |
| 10 | **ESP-MTP** | [arXiv:2603.17942](https://arxiv.org/abs/2603.17942) | Training-free Embedding-Space Probing mask-token synthesis, NATS-pruned candidate tree & batched KV-rollback verification. | [disaggregated_pipeline.hpp](include/disaggregated_pipeline.hpp), [transformer_engine.cpp](src/transformer_engine.cpp) (`EspCandidateTree`, `forward_batched_tree_verify`) | [test_esp_mtp_mask.cpp](tests/test_esp_mtp_mask.cpp), [tree](tests/test_esp_mtp_tree.cpp), [verify](tests/test_esp_mtp_verify.cpp) |
| 11 | **EAGLE** | [arXiv:2401.15077](https://arxiv.org/abs/2401.15077) | Feature-level autoregressive drafting (`[f_t; e_{t+1}]` fusion) and top-$k$ draft tree expansion (Sec. 3). | [spec_attn.hpp](include/spec_attn.hpp), [spec_attn.cpp](src/spec_attn.cpp) (`EagleDraftHead`, `EagleConfig`) | [test_eagle_draft.cpp](tests/test_eagle_draft.cpp) |
| 12 | **Mixtral of Experts** | [arXiv:2401.04088](https://arxiv.org/abs/2401.04088) | 8-expert top-2 softmax routing and weight renormalization (Sec. 2.1). | [moe_router.hpp](include/moe_router.hpp), [moe_router.cpp](src/moe_router.cpp) (`MoEExpertRouter::route_token`) | [test_mixtral_routing.cpp](tests/test_mixtral_routing.cpp) |
| 13 | **DeepSeekMoE** | [arXiv:2401.06066](https://arxiv.org/abs/2401.06066) | Shared expert isolation (un-gated weight 1.0) + fine-grained top-$K_r$ routed expert selection (Sec. 3.1-3.2). | [moe_router.hpp](include/moe_router.hpp), [moe_router.cpp](src/moe_router.cpp) (`DeepSeekMoEConfig`, `route_deepseek_moe`) | [test_deepseek_moe_routing.cpp](tests/test_deepseek_moe_routing.cpp) |
| 14 | **Switch Transformers** | [arXiv:2101.03961](https://arxiv.org/abs/2101.03961) | Top-1 unrenormalized routing, capacity-factor token dropping, and auxiliary load-balancing loss (Sec. 2.1). | [moe_router.hpp](include/moe_router.hpp), [moe_router.cpp](src/moe_router.cpp) (`SwitchConfig`, `route_switch_batch`) | [test_switch_routing.cpp](tests/test_switch_routing.cpp) |
| 15 | **Mamba** | [arXiv:2312.00752](https://arxiv.org/abs/2312.00752) | Selective State Space Model (S6) ZOH discretization and selective scan (Sec. 3.2, Alg. 2). | [ssm_gdn.hpp](include/ssm_gdn.hpp), [ssm_gdn.cpp](src/ssm_gdn.cpp) (`MambaS6Config`, `MambaS6Layer`) | [test_mamba_selective_scan.cpp](tests/test_mamba_selective_scan.cpp) |
| 16 | **GPTQ** | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | Column-by-column Optimal Brain Quantization with Hessian-inverse error compensation (Alg. 1, Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`GptqConfig`, `gptq_quantize_row`) | [test_gptq_quantize.cpp](tests/test_gptq_quantize.cpp) |
| 17 | **QuaRot** | [arXiv:2404.00456](https://arxiv.org/abs/2404.00456) | Outlier-free 4-bit inference via randomized Hadamard rotation (Sec. 2-3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`QuaRotConfig`, `quarot_rotated_dot`) | [test_quarot_rotation.cpp](tests/test_quarot_rotation.cpp) |
| 18 | **Speculative Decoding** | [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) | Exact rejection sampling, residual resampling, and bonus token emission (Alg. 1, Sec. 2.2). | [spec_attn.hpp](include/spec_attn.hpp), [spec_attn.cpp](src/spec_attn.cpp) (`SpeculativeSamplingConfig`, `SpeculativeSampler`) | [test_speculative_decoding.cpp](tests/test_speculative_decoding.cpp) |
| 19 | **DistServe** | [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) | Prefill-decode goodput-optimized disaggregation planner under TTFT/TPOT SLOs (Sec. 3-4, single-node). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) (`DistServeConfig`, `DistServePlanner`) | [test_distserve_planner.py](tests/test_distserve_planner.py) |
| 20 | **BucketServe** | [arXiv:2507.17120](https://arxiv.org/abs/2507.17120) | Length-bucketed dynamic batching to minimize sequence-length padding waste. | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) (`BucketServeConfig`, `BucketServeScheduler`) | [test_bucketserve_scheduler.py](tests/test_bucketserve_scheduler.py) |
| 21 | **FlashAttention-2** | [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | Deferred-rescaling tiled online softmax decode (Sec. 3.1, Alg. 1). | [transformer_ops.hpp](include/transformer_ops.hpp) (`FlashAttention2Config`, `flash_attention2_tiled_decode`) | [test_flash_attention2_decode.cpp](tests/test_flash_attention2_decode.cpp) |
| 22 | **FlashAttention-3** | [arXiv:2407.08608](https://arxiv.org/abs/2407.08608) | Block-wise low-precision KV scaling and tiled online softmax decode (Sec. 3.2-3.3). | [transformer_ops.hpp](include/transformer_ops.hpp) (`FlashAttention3Config`, `flash_attention3_lowprec_decode`) | [test_flash_attention3_decode.cpp](tests/test_flash_attention3_decode.cpp) |
| 23 | **vAttention** | [arXiv:2405.04437](https://arxiv.org/abs/2405.04437) | Virtual-memory-backed contiguous KV-cache abstraction with on-demand physical page mapping (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`VAttentionConfig`, `VAttentionVirtualMapper`) | [test_vattention_mapper.cpp](tests/test_vattention_mapper.cpp) |
| 24 | **PyramidKV** | [arXiv:2406.02069](https://arxiv.org/abs/2406.02069) | Pyramidal layer-wise KV cache budget allocation (Sec. 3.2). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`PyramidKVConfig`, `compute_pyramid_kv_budgets`) | [test_pyramid_kv.cpp](tests/test_pyramid_kv.cpp) |
| 25 | **MiniCache** | [arXiv:2405.14366](https://arxiv.org/abs/2405.14366) | Depth-dimension KV cache merging via Spherical Linear Interpolation (SLERP, Sec. 3.1). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`MiniCacheConfig`, `minicache_slerp_merge`) | [test_minicache_slerp.cpp](tests/test_minicache_slerp.cpp) |
| 26 | **SpinQuant** | [arXiv:2405.16406](https://arxiv.org/abs/2405.16406) | Learned orthogonal rotation (Givens/Cayley) minimizing 4-bit quantization MSE (Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`SpinQuantConfig`, `spinquant_optimize_rotation`) | [test_spinquant_rotation.cpp](tests/test_spinquant_rotation.cpp) |
| 27 | **Online Speculative Decoding** | [arXiv:2310.07177](https://arxiv.org/abs/2310.07177) | Online KL-divergence distillation update of draft logits toward target distribution (Sec. 3). | [spec_attn.hpp](include/spec_attn.hpp), [spec_attn.cpp](src/spec_attn.cpp) (`OnlineSpeculativeConfig`, `OnlineSpeculativeUpdater`) | [test_online_speculative.cpp](tests/test_online_speculative.cpp) |
| 28 | **Staged Speculative Decoding** | [arXiv:2308.04623](https://arxiv.org/abs/2308.04623) | Two-stage hierarchical draft-verify (tiny drafter $\to$ medium drafter $\to$ target, Sec. 3). | [spec_attn.hpp](include/spec_attn.hpp), [spec_attn.cpp](src/spec_attn.cpp) (`StagedSpeculativeConfig`, `StagedSpeculativePipeline`) | [test_staged_speculative.cpp](tests/test_staged_speculative.cpp) |
| 29 | **LCKV** | [arXiv:2405.10637](https://arxiv.org/abs/2405.10637) | Layer-condensed KV cache anchor mapping reducing materialized KV layers (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`LayerCondensedKVConfig`, `map_lckv_layer`) | [test_lckv_mapping.cpp](tests/test_lckv_mapping.cpp) |
| 30 | **FastGen** | [arXiv:2310.01801](https://arxiv.org/abs/2310.01801) | Hybrid KV cache compression combining sink, heavy-hitter, and recent-window tokens (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`FastGenConfig`, `fastgen_select_indices`) | [test_fastgen_compression.cpp](tests/test_fastgen_compression.cpp) |
| 31 | **KVSharer** | [arXiv:2410.18517](https://arxiv.org/abs/2410.18517) | Layer-wise dissimilar KV cache sharing (pairs layers with lowest cosine similarity, Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`KVSharerConfig`, `kvsharer_select_dissimilar_pairs`) | [test_kvsharer_pairing.cpp](tests/test_kvsharer_pairing.cpp) |
| 32 | **PyramidInfer** | [arXiv:2405.12532](https://arxiv.org/abs/2405.12532) | Layer-wise decaying Pivotal Context (PvC) KV compression (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`PyramidInferConfig`, `pyramidinfer_layer_select`) | [test_pyramidinfer.cpp](tests/test_pyramidinfer.cpp) |
| 33 | **Not All Experts are Equal** | [arXiv:2402.14800](https://arxiv.org/abs/2402.14800) | Dynamic expert skipping when secondary routing weight is below threshold (Sec. 3). | [moe_router.hpp](include/moe_router.hpp), [moe_router.cpp](src/moe_router.cpp) (`ExpertSkippingConfig`, `route_with_expert_skipping`) | [test_expert_skipping.cpp](tests/test_expert_skipping.cpp) |
| 34 | **Preble** | [arXiv:2407.00023](https://arxiv.org/abs/2407.00023) | Prefix-aware load-balanced prompt scheduling (E2: Exploitation + Exploration, Sec. 4). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) (`PrebleConfig`, `PreblePromptScheduler`) | [test_preble_scheduler.py](tests/test_preble_scheduler.py) |
| 35 | **CacheGen** | [arXiv:2310.07240](https://arxiv.org/abs/2310.07240) | Layer-wise adaptive bitwidth + temporal delta encoding for KV streaming (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`CacheGenConfig`, `cachegen_delta_encode_decode`) | [test_cachegen_delta.cpp](tests/test_cachegen_delta.cpp) |
| 36 | **Eigen Attention** | [arXiv:2408.05646](https://arxiv.org/abs/2408.05646) | Low-rank orthogonal basis projection for KV cache compression (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`EigenAttentionConfig`, `eigen_attention_project`) | [test_eigen_attention.cpp](tests/test_eigen_attention.cpp) |
| 37 | **LayerKV** | [arXiv:2410.00428](https://arxiv.org/abs/2410.00428) | Layer-wise KV cache offloading & pipelined prefetching (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`LayerKVConfig`, `LayerKVManager`) | [test_layerkv_manager.cpp](tests/test_layerkv_manager.cpp) |
| 38 | **InfiniGen** | [arXiv:2406.19707](https://arxiv.org/abs/2406.19707) | Speculative partial-channel KV prefetching for offloaded KV caches (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`InfiniGenConfig`, `infinigen_speculative_prefetch`) | [test_infinigen_prefetch.cpp](tests/test_infinigen_prefetch.cpp) |
| 39 | **Faster Cascades via Speculative Decoding** | [arXiv:2405.19261](https://arxiv.org/abs/2405.19261) | Speculative cascade deferral rule combining drafter confidence with target verification (Sec. 3). | [spec_attn.hpp](include/spec_attn.hpp), [spec_attn.cpp](src/spec_attn.cpp) (`CascadeSpeculativeConfig`, `CascadeSpeculativeRouter`) | [test_cascade_speculative.cpp](tests/test_cascade_speculative.cpp) |
| 40 | **TurboSpec** | [arXiv:2406.14066](https://arxiv.org/abs/2406.14066) | Closed-loop speculation length ($\gamma$) control for serving goodput (Sec. 4). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) (`TurboSpecConfig`, `TurboSpecController`) | [test_turbospec_controller.py](tests/test_turbospec_controller.py) |
| 41 | **KV-CAR** | [arXiv:2512.06727](https://arxiv.org/abs/2512.06727) | Linear autoencoder compression and reconstruction for KV cache (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`KVCARConfig`, `kvcar_encode`, `kvcar_decode`) | [test_kvcar_autoencoder.cpp](tests/test_kvcar_autoencoder.cpp) |
| 42 | **KVLink** | [arXiv:2502.16002](https://arxiv.org/abs/2502.16002) | RoPE-repositioned KV cache reuse at arbitrary position offsets (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`KVLinkConfig`, `kvlink_reposition_rope_key`) | [test_kvlink_rope.cpp](tests/test_kvlink_rope.cpp) |
| 43 | **G-KV** | [arXiv:2512.00504](https://arxiv.org/abs/2512.00504) | Decoding-time KV cache eviction with global-attention EMA scoring (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`GKVConfig`, `GKVTracker`) | [test_gkv_eviction.cpp](tests/test_gkv_eviction.cpp) |
| 44 | **WindowKV** | [arXiv:2503.17922](https://arxiv.org/abs/2503.17922) | Task-adaptive group-wise localized KV window selection (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`WindowKVConfig`, `windowkv_select_window`) | [test_windowkv.cpp](tests/test_windowkv.cpp) |
| 45 | **ExpertFlow** | [arXiv:2410.17954](https://arxiv.org/abs/2410.17954) | Predictive expert caching and locality-aware token scheduling (Sec. 3). | [moe_router.hpp](include/moe_router.hpp), [moe_router.cpp](src/moe_router.cpp) (`ExpertFlowConfig`, `schedule_tokens_by_expert_locality`) | [test_expertflow_scheduler.cpp](tests/test_expertflow_scheduler.cpp) |
| 46 | **Coupled Quantization** | [arXiv:2405.03917](https://arxiv.org/abs/2405.03917) | 1-bit per channel coupled group quantization for KV cache (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`CoupledQuantConfig`, `coupled_quantize_1bit_dequant`) | [test_coupled_quant.cpp](tests/test_coupled_quant.cpp) |
| 47 | **RASD** | [arXiv:2503.03434](https://arxiv.org/abs/2503.03434) | Retrieval-augmented speculative drafting from matched context suffixes (Sec. 3). | [spec_attn.hpp](include/spec_attn.hpp), [spec_attn.cpp](src/spec_attn.cpp) (`RASDConfig`, `RASDDrafter`) | [test_rasd_drafter.cpp](tests/test_rasd_drafter.cpp) |
| 48 | **KurTail** | [arXiv:2503.01483](https://arxiv.org/abs/2503.01483) | Kurtosis-guided outlier clipping for low-bit LLM quantization (Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`KurTailConfig`, `kurtail_quantize`) | [test_kurtail_quant.cpp](tests/test_kurtail_quant.cpp) |
| 49 | **Lossless KV 2%** | [arXiv:2410.15252](https://arxiv.org/abs/2410.15252) | Exact sparse-index lossless KV compression and reconstruction (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`LosslessKV2PctConfig`, `lossless_kv_compress`, `lossless_kv_decompress`) | [test_lossless_kv_2pct.cpp](tests/test_lossless_kv_2pct.cpp) |
| 50 | **Residual VQ** | [arXiv:2410.15704](https://arxiv.org/abs/2410.15704) | Multi-stage residual vector quantization (RVQ) for KV cache compression (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`ResidualVQConfig`, `residual_vq_encode_decode`) | [test_residual_vq.cpp](tests/test_residual_vq.cpp) |
| 51 | **CSKV** | [arXiv:2409.10593](https://arxiv.org/abs/2409.10593) | Channel-wise KV cache shrinking retaining top-energy channels (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`CSKVConfig`, `cskv_shrink_channels`) | [test_cskv_shrinking.cpp](tests/test_cskv_shrinking.cpp) |
| 52 | **Conveyor** | [arXiv:2406.00059](https://arxiv.org/abs/2406.00059) | Tool-aware LLM serving with early partial tool-call dispatch (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) (`ConveyorConfig`, `ConveyorToolScheduler`) | [test_conveyor_scheduler.py](tests/test_conveyor_scheduler.py) |
| 53 | **AhaKV** | [arXiv:2506.03762](https://arxiv.org/abs/2506.03762) | Adaptive holistic attention-driven KV eviction with recency decay (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`AhaKVConfig`, `ahakv_select_retained`) | [test_ahakv_eviction.cpp](tests/test_ahakv_eviction.cpp) |
| 54 | **TimelyLLM** | [arXiv:2412.18695](https://arxiv.org/abs/2412.18695) | Urgency-based segmented EDF scheduling for time-sensitive requests (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) (`TimelyLLMConfig`, `TimelyLLMScheduler`) | [test_timelyllm_scheduler.py](tests/test_timelyllm_scheduler.py) |
| 55 | **Mell** | [arXiv:2501.06709](https://arxiv.org/abs/2501.06709) | Multi-GPU KV cache load balancing and migration (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`MellConfig`, `MellKVBalancer`) | [test_mell_balancer.cpp](tests/test_mell_balancer.cpp) |
| 56 | **MEDA** | [arXiv:2502.17599](https://arxiv.org/abs/2502.17599) | Dynamic KV cache allocation proportional to layer attention entropy (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`MEDAConfig`, `meda_allocate_layer_budgets`) | [test_meda_allocation.cpp](tests/test_meda_allocation.cpp) |
| 57 | **SpindleKV** | [arXiv:2507.06517](https://arxiv.org/abs/2507.06517) | Spindle-shaped layer-wise KV budget allocation peaking in middle layers (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`SpindleKVConfig`, `spindlekV_allocate_budgets`) | [test_spindlekV.cpp](tests/test_spindlekV.cpp) |
| 58 | **EVICPRESS** | [arXiv:2512.14946](https://arxiv.org/abs/2512.14946) | Joint KV-cache compression (bitwidth) and eviction within a bit budget (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`EvicPressConfig`, `evicpress_joint_allocate`) | [test_evicpress.cpp](tests/test_evicpress.cpp) |
| 59 | **Unified PD** | [arXiv:2508.01989](https://arxiv.org/abs/2508.01989) | Adaptive switching between aggregated and disaggregated PD serving (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) (`UnifiedPDConfig`, `UnifiedPDScheduler`) | [test_unified_pd_scheduler.py](tests/test_unified_pd_scheduler.py) |
| 60 | **Token Latency Fairness** | [arXiv:2609.18112](https://arxiv.org/abs/2609.18112) | Multi-tenant performance isolation via least-served-first token scheduling (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) (`FairnessConfig`, `MultiTenantFairScheduler`) | [test_fairness_scheduler.py](tests/test_fairness_scheduler.py) |
| 61 | **LUMEN** | [arXiv:2606.17787](https://arxiv.org/abs/2606.17787) | Coordinated failure recovery via KV-migrate or chunked-prefill recompute (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) (`LumenRecoveryConfig`, `LumenRecoveryCoordinator`) | [test_lumen_recovery.py](tests/test_lumen_recovery.py) |
| 62 | **SpecMemo** | [arXiv:2506.01986](https://arxiv.org/abs/2506.01986) | Lightweight n-gram suffix-memoization speculative drafter (Sec. 3). | [spec_attn.hpp](include/spec_attn.hpp), [spec_attn.cpp](src/spec_attn.cpp) (`SpecMemoConfig`, `SpecMemoNgramCache`) | [test_specmemo_ngram.cpp](tests/test_specmemo_ngram.cpp) |
| 63 | **Multi-Context Sparse Attention** | [arXiv:2508.11661](https://arxiv.org/abs/2508.11661) | Cross-context sparse KV selection via representative key summaries (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`MultiContextSparseConfig`, `select_relevant_contexts`) | [test_multi_context_sparse.cpp](tests/test_multi_context_sparse.cpp) |
| 64 | **GPU-Accelerated INT8 KV** | [arXiv:2601.04719](https://arxiv.org/abs/2601.04719) | Per-token symmetric INT8 KV cache quantization and dequantization (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`Int8KVConfig`, `int8_kv_quantize_dequantize`) | [test_int8_kv.cpp](tests/test_int8_kv.cpp) |
| 65 | **MetaKV** | [arXiv:2609.07966](https://arxiv.org/abs/2609.07966) | Adaptive KV cache compression under strict memory-budget constraints (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`MetaKVConfig`, `metakv_adaptive_compress`) | [test_metakv_compression.cpp](tests/test_metakv_compression.cpp) |
| 66 | **NetKV** | [arXiv:2606.03910](https://arxiv.org/abs/2606.03910) | Network-aware decode instance selection for disaggregated LLM inference (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) (`NetKVConfig`, `NetKVInstanceSelector`) | [test_netkv_selector.py](tests/test_netkv_selector.py) |
| 67 | **$A^3$** | [arXiv:2511.17560](https://arxiv.org/abs/2511.17560) | Attention-aware weighted KV cache fusion (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`A3FusionConfig`, `a3_fuse_kv_pair`) | [test_a3_kv_fusion.cpp](tests/test_a3_kv_fusion.cpp) |
| 68 | **Behavior-Preserving KV** | [arXiv:2610.06479](https://arxiv.org/abs/2610.06479) | KL-bounded KV eviction preserving output attention distribution (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`BehaviorPreservingKVConfig`, `behavior_preserving_prune`) | [test_behavior_preserving_kv.cpp](tests/test_behavior_preserving_kv.cpp) |
| 69 | **AnTKV** | [arXiv:2506.19505](https://arxiv.org/abs/2506.19505) | Anchor-token-aware KV quantization preserving high-norm anchor tokens in FP32 (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`AnTKVConfig`, `antkv_quantize_with_anchors`) | [test_antkv.cpp](tests/test_antkv.cpp) |
| 70 | **KVReviver** | [arXiv:2512.17917](https://arxiv.org/abs/2512.17917) | Reversible KV cache compression with sketch-based token reconstruction (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`KVReviverConfig`, `kvreviver_sketch_and_reconstruct`) | [test_kvreviver_sketch.cpp](tests/test_kvreviver_sketch.cpp) |
| 71 | **Decoding Speculative Decoding** | [arXiv:2402.01528](https://arxiv.org/abs/2402.01528) | Analytical speedup model & optimal draft-length ($\gamma^*$) selection (Sec. 3). | [spec_attn.hpp](include/spec_attn.hpp), [spec_attn.cpp](src/spec_attn.cpp) (`OptimalSpecLenConfig`, `compute_optimal_speculative_length`) | [test_optimal_spec_len.cpp](tests/test_optimal_spec_len.cpp) |
| 72 | **ScaleLLM** | [arXiv:2408.00008](https://arxiv.org/abs/2408.00008) | Token-budgeted continuous batching with decode-first admission (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) (`ScaleLLMConfig`, `ScaleLLMBudgetRouter`) | [test_scalellm_router.py](tests/test_scalellm_router.py) |
| 73 | **Speculative Speculative Decoding** | [arXiv:2603.03251](https://arxiv.org/abs/2603.03251) | Pre-drafted next-step branch cache overlapping draft and verification (Sec. 3). | [spec_attn.hpp](include/spec_attn.hpp), [spec_attn.cpp](src/spec_attn.cpp) (`SpecSpecConfig`, `SpecSpecPrefetcher`) | [test_spec_spec_decoding.cpp](tests/test_spec_spec_decoding.cpp) |
| 74 | **Hybrid Self-Speculative** | [arXiv:2605.01106](https://arxiv.org/abs/2605.01106) | Skip quadratic attention layers during hybrid SSM+Attention draft pass (Sec. 3). | [spec_attn.hpp](include/spec_attn.hpp), [spec_attn.cpp](src/spec_attn.cpp) (`HybridSelfSpecConfig`, `hybrid_self_spec_draft_layers`) | [test_hybrid_self_spec.cpp](tests/test_hybrid_self_spec.cpp) |
| 75 | **Hybrid Spark** | [arXiv:2611.05611](https://arxiv.org/abs/2611.05611) | Content-adaptive drafter selection based on token entropy (Sec. 3). | [spec_attn.hpp](include/spec_attn.hpp), [spec_attn.cpp](src/spec_attn.cpp) (`HybridSparkConfig`, `hybrid_spark_select_drafter`) | [test_hybrid_spark.cpp](tests/test_hybrid_spark.cpp) |
| 76 | **FluidPD** | [arXiv:2610.06917](https://arxiv.org/abs/2610.06917) | In-place elasticity for SLO-aware prefill-decode disaggregated serving (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) (`FluidPDConfig`, `FluidPDElasticController`) | [test_fluidpd_elastic.py](tests/test_fluidpd_elastic.py) |
| 77 | **Callo** | [arXiv:2611.18459](https://arxiv.org/abs/2611.18459) | Speculative decoding on invalidated KV under PD disaggregation (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) (`CalloConfig`, `CalloRecoveryRouter`) | [test_callo_router.py](tests/test_callo_router.py) |
| 78 | **ELDR** | [arXiv:2607.00466](https://arxiv.org/abs/2607.00466) | Expert-locality-aware decode routing for PD-disaggregated MoE serving (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) (`ELDRConfig`, `ELDRDecodeRouter`) | [test_eldr_router.py](tests/test_eldr_router.py) |
| 79 | **PDTrim** | [arXiv:2509.04467](https://arxiv.org/abs/2509.04467) | Targeted KV-cache pruning prior to prefill-to-decode transfer (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) (`PDTrimConfig`, `PDTrimPruner`) | [test_pdtrim_pruner.py](tests/test_pdtrim_pruner.py) |
| 80 | **DualScale** | [arXiv:2602.18755](https://arxiv.org/abs/2602.18755) | Phase-aware DVFS frequency scaling for prefill vs. decode nodes (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) (`DualScaleConfig`, `DualScaleDVFSController`) | [test_dualscale_dvfs.py](tests/test_dualscale_dvfs.py) |
| 81 | **SpectrumKV** | [arXiv:2606.08635](https://arxiv.org/abs/2606.08635) | Per-token mixed-precision KV cache transfer for PD disaggregation (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) (`SpectrumKVConfig`, `SpectrumKVTransferPlanner`) | [test_spectrumkv_transfer.py](tests/test_spectrumkv_transfer.py) |
| 82 | **SLO-Aware Resource Allocation** | [arXiv:2603.04716](https://arxiv.org/abs/2603.04716) | Minimum $(N_p, N_d)$ worker provisioning for TTFT/TPOT SLOs (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) (`SLOResourceConfig`, `SLOResourceAllocator`) | [test_slo_allocator.py](tests/test_slo_allocator.py) |
| 83 | **Cross-Model Autoscaling** | [arXiv:2609.29160](https://arxiv.org/abs/2609.29160) | Shared-GPU-budget autoscaling across co-hosted models (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) (`CrossModelAutoscaleConfig`, `CrossModelAutoscaler`) | [test_cross_model_autoscaler.py](tests/test_cross_model_autoscaler.py) |
| 84 | **VisCache** | [arXiv:2608.24063](https://arxiv.org/abs/2608.24063) | Modality-aware visual KV cache pruning preserving all text tokens (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`VisCacheConfig`, `viscache_prune_visual_tokens`) | [test_viscache.cpp](tests/test_viscache.cpp) |
| 85 | **SGD-KV** | [arXiv:2609.03235](https://arxiv.org/abs/2609.03235) | Summarization-guided KV cache compression (summary vector + exact recent window, Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`SGDKVConfig`, `sgdkv_compress_segment`) | [test_sgdkv.cpp](tests/test_sgdkv.cpp) |
| 86 | **PrefillShare** | [arXiv:2602.12029](https://arxiv.org/abs/2602.12029) | Shared prefill KV reuse across multi-LLM disaggregated serving (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) (`PrefillShareConfig`, `PrefillShareRegistry`) | [test_prefillshare.py](tests/test_prefillshare.py) |
| 87 | **BanaServe** | [arXiv:2510.13223](https://arxiv.org/abs/2510.13223) | Unified KV cache load balancing via dynamic migration (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`BanaServeConfig`, `banaserve_compute_migration`) | [test_banaserve.cpp](tests/test_banaserve.cpp) |
| 88 | **SmartGen** | [arXiv:2607.28150](https://arxiv.org/abs/2607.28150) | Selective KV cache transfer for disaggregated LLM inference (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`SmartGenConfig`, `smartgen_select_transfer_blocks`) | [test_smartgen_transfer.cpp](tests/test_smartgen_transfer.cpp) |
| 89 | **Economical KV Reuse** | [arXiv:2503.14647](https://arxiv.org/abs/2503.14647) | Selective boundary-token recomputation for concatenated stored KV caches (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`EconomicalKVReuseConfig`, `select_recompute_boundary_tokens`) | [test_economical_kv_reuse.cpp](tests/test_economical_kv_reuse.cpp) |
| 90 | **Bounded-Cache Transformer** | [arXiv:2411.15785](https://arxiv.org/abs/2411.15785) | Predefined fixed-capacity KV cache ring buffer (Sec. 3). | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`BoundedCacheConfig`, `BoundedKVRingBuffer`) | [test_bounded_cache.cpp](tests/test_bounded_cache.cpp) |
| 91 | **ButterflyQuant** | [arXiv:2509.09679](https://arxiv.org/abs/2509.09679) | Orthogonal butterfly Givens-network transform + low-bit quantization (Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`ButterflyQuantConfig`, `butterfly_transform`, `butterfly_quantize`) | [test_butterfly_quant.cpp](tests/test_butterfly_quant.cpp) |
| 92 | **Bias Compensation Quant** | [arXiv:2404.01892](https://arxiv.org/abs/2404.01892) | Activation-weighted bias compensation for unbiased quantized linear outputs (Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`BiasCompQuantConfig`, `compute_bias_compensation`) | [test_bias_comp_quant.cpp](tests/test_bias_comp_quant.cpp) |
| 93 | **INT-FlashAttention** | [arXiv:2409.16997](https://arxiv.org/abs/2409.16997) | Symmetric INT8 Q/K/V tiled online softmax decode (Sec. 3). | [transformer_ops.hpp](include/transformer_ops.hpp) (`IntFlashAttentionConfig`, `int_flash_attention_decode`) | [test_int_flash_attention.cpp](tests/test_int_flash_attention.cpp) |
| 94 | **FlashMask** | [arXiv:2410.01359](https://arxiv.org/abs/2410.01359) | $O(N)$ interval-based attention mask extension for tiled online softmax (Sec. 3). | [transformer_ops.hpp](include/transformer_ops.hpp) (`FlashMaskConfig`, `flashmask_tiled_decode`) | [test_flashmask_decode.cpp](tests/test_flashmask_decode.cpp) |
| 95 | **LampAttention** | [arXiv:2609.39361](https://arxiv.org/abs/2609.39361) | Look-ahead mixed-precision FlashAttention decode (Sec. 3). | [transformer_ops.hpp](include/transformer_ops.hpp) (`LampAttentionConfig`, `lamp_attention_decode`) | [test_lamp_attention.cpp](tests/test_lamp_attention.cpp) |
| 96 | **CoreQ** | [arXiv:2602.05902](https://arxiv.org/abs/2602.05902) | Mismatch-corrected successive rounding for LLM quantization (Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`CoreQConfig`, `coreq_successive_round`) | [test_coreq_rounding.cpp](tests/test_coreq_rounding.cpp) |
| 97 | **MosaicQuant** | [arXiv:2606.15652](https://arxiv.org/abs/2606.15652) | Inlier-outlier disaggregation for unified 4-bit LLM quantization (Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`MosaicQuantConfig`, `mosaic_quantize`) | [test_mosaic_quant.cpp](tests/test_mosaic_quant.cpp) |
| 98 | **SpectrumQuant** | [arXiv:2610.20303](https://arxiv.org/abs/2610.20303) | Spectral variance alignment + low-bit quantization (Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`SpectrumQuantConfig`, `spectrum_align_quantize`) | [test_spectrum_quant.cpp](tests/test_spectrum_quant.cpp) |
| 99 | **BTC-LLM** | [arXiv:2506.12040](https://arxiv.org/abs/2506.12040) | Sub-1-bit LLM quantization via binary codebook matching (Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`BtcLlmConfig`, `btc_sub1bit_quantize`) | [test_btc_sub1bit.cpp](tests/test_btc_sub1bit.cpp) |
| 100 | **WINDQuant** | [arXiv:2605.26660](https://arxiv.org/abs/2605.26660) | Global mixed-precision bitwidth allocation (`{2, 4, 8}`-bit) under `avg_bits` budget (Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`WINDQuantConfig`, `windquant_allocate_layer_bits`) | [test_windquant.cpp](tests/test_windquant.cpp) |
| 101 | **FP4 Quantization** | [arXiv:2501.17116](https://arxiv.org/abs/2501.17116) | Block-scaled E2M1 FP4 quantization and dequantization (Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`FP4Config`, `fp4_e2m1_quantize`) | [test_fp4_e2m1.cpp](tests/test_fp4_e2m1.cpp) |
| 102 | **WUSH** | [arXiv:2512.00956](https://arxiv.org/abs/2512.00956) | Weighted/scaled Hadamard adaptive transform for low-bit quantization (Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`WushConfig`, `wush_adaptive_quantize`) | [test_wush_quant.cpp](tests/test_wush_quant.cpp) |
| 103 | **H2O: Heavy-Hitter Oracle** | [arXiv:2306.14048](https://arxiv.org/abs/2306.14048) | Heavy-hitter + recent KV eviction policy protecting high-attention blocks inside bucketed LRU. | [partition_manager.hpp](include/partition_manager.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`EvictionPolicy::HEAVY_HITTER`) | [test_heavy_hitter_eviction.cpp](tests/test_heavy_hitter_eviction.cpp) |
| 104 | **KV Cache Translation** | [arXiv:2607.28979](https://arxiv.org/abs/2607.28979) | Cross-model linear KV cache projection between heterogeneous head/hidden dimensions. | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`KVCacheTranslationConfig`, `translate_kv_cache_linear`) | [test_kv_cache_translation.cpp](tests/test_kv_cache_translation.cpp) |
| 105 | **HybridKV** | [arXiv:2604.05887](https://arxiv.org/abs/2604.05887) | Modality-aware separate retention budgets for text vs vision KV tokens in MLLMs. | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`HybridKVConfig`, `hybridkv_select_tokens`) | [test_hybridkv.cpp](tests/test_hybridkv.cpp) |
| 106 | **Multi-LoRA & KV Cache Management** | [arXiv:2505.03756](https://arxiv.org/abs/2505.03756) | Joint GPU block partitioning between LoRA adapter slots and admitted KV cache requests. | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`MultiLoRAKVConfig`, `plan_multilora_kv_allocation`) | [test_multilora_kv.cpp](tests/test_multilora_kv.cpp) |
| 107 | **MPCache** | [arXiv:2501.06807](https://arxiv.org/abs/2501.06807) | MPC-friendly KV eviction preserving static prefix/sink tokens plus top proxy-scored tail slots. | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`MPCacheConfig`, `mpcache_select_indices`) | [test_mpcache.cpp](tests/test_mpcache.cpp) |
| 108 | **Unified AI Gateway** | [arXiv:2609.06940](https://arxiv.org/abs/2609.06940) | Joint model-routing and KV-affinity selector combining quality, cost, and warm prefix-hit bonus. | [paged_cache.hpp](include/paged_cache.hpp), [paged_cache.cpp](src/paged_cache.cpp) (`UnifiedGatewayConfig`, `select_gateway_route`) | [test_unified_ai_gateway.cpp](tests/test_unified_ai_gateway.cpp) |
| 109 | **Greedy Hadamard Alignment** | [arXiv:2612.01389](https://arxiv.org/abs/2612.01389) | Greedy coordinate sign-flip optimization under FWHT to minimize peak quantization magnitude. | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`GreedyHadamardConfig`, `greedy_hadamard_align`) | [test_greedy_hadamard.cpp](tests/test_greedy_hadamard.cpp) |
| 110 | **Babai-GPTQ** | [arXiv:2507.18553](https://arxiv.org/abs/2507.18553) | Back-substitution nearest-plane quantization over upper-triangular Cholesky/QR factor $R$. | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`BabaiGPTQConfig`, `babai_nearest_plane_quantize`) | [test_babai_gptq.cpp](tests/test_babai_gptq.cpp) |
| 111 | **REAL-Q** | [arXiv:2609.00049](https://arxiv.org/abs/2609.00049) | E2E quantization via dynamic gradient-descent optimization of the quantization scale against output MSE (Sec. 3). | [quantization.hpp](include/quantization.hpp), [quantization.cpp](src/quantization.cpp) (`RealQConfig`, `realq_optimize_scale`) | [test_realq.cpp](tests/test_realq.cpp) |
| 112 | **IANUS** | [arXiv:2410.15008](https://arxiv.org/abs/2410.15008) | Unified NPU-PIM memory placement: PIM near-memory execution when the working set fits PIM banks, else NPU (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_ianus_unified_memory.py](tests/test_ianus_unified_memory.py) |
| 113 | **Layer-wise CPU-GPU Scheduling** | [arXiv:2611.01393](https://arxiv.org/abs/2611.01393) | Layer-wise CPU/GPU placement for memory-limited GPUs: in-order GPU residency until the byte budget is exhausted (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_layerwise_cpugpu_schedule.py](tests/test_layerwise_cpugpu_schedule.py) |
| 114 | **Uncertainty-Gated Offloading** | [arXiv:2602.07958](https://arxiv.org/abs/2602.07958) | Token-level uncertainty gating: high-uncertainty tokens stay local (accurate path), confident tokens offload for delay (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_uncertainty_offloading.py](tests/test_uncertainty_offloading.py) |
| 115 | **Reliability-Gated Offloading** | [arXiv:2607.20481](https://arxiv.org/abs/2607.20481) | Controllable-ratio offloading without training: reliability gate offloads exactly the target fraction of least-reliable tokens (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_reliability_gate_routing.py](tests/test_reliability_gate_routing.py) |
| 116 | **LOIP Pipeline** | [arXiv:2512.21835](https://arxiv.org/abs/2512.21835) | Lossless offloading pipeline planning via two-stage flow-shop makespan with overlapped CPU/GPU chunks (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_loip_pipeline.py](tests/test_loip_pipeline.py) |
| 117 | **Prorsa** | [arXiv:2610.16592](https://arxiv.org/abs/2610.16592) | Agentic-RL PD disaggregation: proportional rollout/training worker allocation by load (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_prorsa_allocator.py](tests/test_prorsa_allocator.py) |
| 118 | **Disaggregation Payoff Simulator** | [arXiv:2608.03741](https://arxiv.org/abs/2608.03741) | Analytical payoff check: disaggregation pays only when the interference penalty exceeds KV transfer cost (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_disaggregation_payoff.py](tests/test_disaggregation_payoff.py) |
| 119 | **SPAD Provisioning** | [arXiv:2510.08544](https://arxiv.org/abs/2510.08544) | Specialized prefill/decode hardware provisioning: minimal integer unit counts meeting stage throughput demand (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_spad_provisioner.py](tests/test_spad_provisioner.py) |
| 120 | **Unified PD Routing** | [arXiv:2612.14893](https://arxiv.org/abs/2612.14893) | Unified one-pass PD routing by prompt fraction: prefill-heavy requests take the disaggregated path (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_unified_pd_routing.py](tests/test_unified_pd_routing.py) |
| 121 | **Power-Aware PD Provisioning** | [arXiv:2609.24639](https://arxiv.org/abs/2609.24639) | Power-capped PD provisioning: greedy best-throughput-per-watt unit allocation under a watt budget (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_power_aware_provisioning.py](tests/test_power_aware_provisioning.py) |
| 122 | **DUET Layer Placement** | [arXiv:2603.15530](https://arxiv.org/abs/2603.15530) | DUET disaggregated hybrid placement: SSM layers to the prefill node, attention/MLP layers to the decode node (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_duet_layer_placement.py](tests/test_duet_layer_placement.py) |
| 123 | **PDD Datacenter Placement** | [arXiv:2609.13161](https://arxiv.org/abs/2609.13161) | Cross-datacenter placement minimizing compute-plus-transfer latency over heterogeneous sites (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_pdd_datacenter_placement.py](tests/test_pdd_datacenter_placement.py) |
| 124 | **GPU-PNM Shared DRAM** | [arXiv:2610.26131](https://arxiv.org/abs/2610.26131) | Shared-DRAM GPU/PNM KV placement: HBM-first fill with PNM-bank spill (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_gpu_pnm_sharing.py](tests/test_gpu_pnm_sharing.py) |
| 125 | **PPD Multi-turn Ordering** | [arXiv:2603.13358](https://arxiv.org/abs/2603.13358) | Multi-turn PPD ordering: schedule turns by ascending incremental (uncached) prefill tokens (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_ppd_turn_ordering.py](tests/test_ppd_turn_ordering.py) |
| 126 | **Cronus Partial Disaggregation** | [arXiv:2509.17357](https://arxiv.org/abs/2509.17357) | Partial disaggregation for heterogeneous clusters: contiguous remote layer suffix sized by remote fraction (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_cronus_partial_split.py](tests/test_cronus_partial_split.py) |
| 127 | **Split-Decode Evaluator** | [arXiv:2611.08299](https://arxiv.org/abs/2611.08299) | Split-decode decision: split only when aggregate per-token decode savings exceed KV transfer cost (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_split_decode_evaluator.py](tests/test_split_decode_evaluator.py) |
| 128 | **Disaggregated Prefill System** | [arXiv:2509.17542](https://arxiv.org/abs/2509.17542) | End-to-end PD system plan: prefill, KV-transfer, and decode stage latencies with total request latency (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_disaggregated_prefill_system.py](tests/test_disaggregated_prefill_system.py) |
| 129 | **Attention-FFN Dissection Placement** | [arXiv:2607.25498](https://arxiv.org/abs/2607.25498) | Operator-level dissection placement: attention and FFN layers assigned to specialized nodes (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_attention_ffn_placement.py](tests/test_attention_ffn_placement.py) |
| 130 | **Revisited Disaggregation Evaluator** | [arXiv:2601.08833](https://arxiv.org/abs/2601.08833) | Performance-energy revisit: weighted combined-cost verdict for colocated vs disaggregated serving (Sec. 3). | [disaggregated_plane.py](python/nexus_llm/disaggregated_plane.py) | [test_revisited_disaggregation.py](tests/test_revisited_disaggregation.py) |
| 131 | **Multi-core Architecture Exploration** | [arXiv:2510.05632](https://arxiv.org/abs/2510.05632) | Multi-core serving design-space exploration: latency-optimal core count under synchronization overhead (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_multicore_exploration.py](tests/test_multicore_exploration.py) |
| 132 | **Cold Start Analysis** | [arXiv:2606.07362](https://arxiv.org/abs/2606.07362) | Cold-start mitigation: largest-artifact-first preloading order and ready-fraction tracking (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_cold_start_warmup.py](tests/test_cold_start_warmup.py) |
| 133 | **Thought Graph Traversal** | [arXiv:2506.11989](https://arxiv.org/abs/2506.11989) | Best-first thought-graph expansion for test-time scaling under a node budget (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_thought_graph_traversal.py](tests/test_thought_graph_traversal.py) |
| 134 | **Kalypso Relational Serving** | [arXiv:2607.23815](https://arxiv.org/abs/2607.23815) | Relational serving: equi-join grouping of requests by shared prefix for shared prefill (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_kalypso_relational.py](tests/test_kalypso_relational.py) |
| 135 | **ExaServe Hierarchical Scheduling** | [arXiv:2609.10812](https://arxiv.org/abs/2609.10812) | Hierarchical exascale scheduling via longest-processing-time group assignment (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_exaserve_scheduler.py](tests/test_exaserve_scheduler.py) |
| 136 | **Tropical SLO-Aware Routing** | [arXiv:2606.16264](https://arxiv.org/abs/2606.16264) | SLO-aware best-fit routing: latest-freeing worker that still meets the deadline (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_tropical_slo_routing.py](tests/test_tropical_slo_routing.py) |
| 137 | **BurstGPT Workload Characterization** | [arXiv:2401.17644](https://arxiv.org/abs/2401.17644) | Workload burst characterization: peak-to-mean ratio and coefficient of variation per window (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_burstgpt_characterization.py](tests/test_burstgpt_characterization.py) |
| 138 | **Software Aging Rejuvenation** | [arXiv:2606.11916](https://arxiv.org/abs/2606.11916) | Aging-aware rejuvenation: linear degradation model triggers restart past a slowdown threshold (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_software_aging.py](tests/test_software_aging.py) |
| 139 | **Sustainability-Aware Serving** | [arXiv:2609.35569](https://arxiv.org/abs/2609.35569) | Multi-dimensional sustainability scoring over energy, water, and CO2 beyond energy alone (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_sustainability_scoring.py](tests/test_sustainability_scoring.py) |
| 140 | **Cost-Efficiency over Heterogeneous GPUs** | [arXiv:2502.00722](https://arxiv.org/abs/2502.00722) | Heterogeneous GPU cost-efficiency: cheapest dollars-per-token GPU meeting throughput demand (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_cost_efficiency_gpus.py](tests/test_cost_efficiency_gpus.py) |
| 141 | **MoE Network Topology Selection** | [arXiv:2605.00254](https://arxiv.org/abs/2605.00254) | MoE collective topology choice from ring-vs-mesh all-to-all latency estimates (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_moe_topology_selection.py](tests/test_moe_topology_selection.py) |
| 142 | **Dynamic Module Scaling** | [arXiv:2507.18006](https://arxiv.org/abs/2507.18006) | Load-proportional replica scaling per serving module, clamped to a maximum scale factor (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_dynamic_module_scaling.py](tests/test_dynamic_module_scaling.py) |
| 143 | **3D-DRAM Tile Packing** | [arXiv:2603.04797](https://arxiv.org/abs/2603.04797) | First-fit-decreasing tile packing into capacity-bounded 3D-DRAM stacks (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_3ddram_tile_packing.py](tests/test_3ddram_tile_packing.py) |
| 144 | **Workload Drift Detection** | [arXiv:2608.13573](https://arxiv.org/abs/2608.13573) | Workload drift detection via z-score test of recent windows against the baseline (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_workload_drift.py](tests/test_workload_drift.py) |
| 145 | **Agentic Workflow DAG Scheduling** | [arXiv:2603.16104](https://arxiv.org/abs/2603.16104) | Critical-path list scheduling over agentic workflow DAGs (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_agentic_workflow_dag.py](tests/test_agentic_workflow_dag.py) |
| 146 | **BOute Multi-Objective Selection** | [arXiv:2602.10729](https://arxiv.org/abs/2602.10729) | Pareto-frontier selection over cost/latency for heterogeneous serving configurations (Sec. 3). | [continuous_batcher.py](python/nexus_llm/continuous_batcher.py) | [test_boute_pareto.py](tests/test_boute_pareto.py) |
| 147 | **Systematic Quantization Characterization** | [arXiv:2508.16712](https://arxiv.org/abs/2508.16712) | Systematic per-bitwidth error characterization with efficiency-penalized operating-point selection (Sec. 4). | [quantization.cpp](src/quantization.cpp) | [test_quant_characterization.cpp](tests/test_quant_characterization.cpp) |
| 148 | **Exploiting LLM Quantization** | [arXiv:2405.18137](https://arxiv.org/abs/2405.18137) | Outlier-channel exploitation: dominant-peak channels get extra bits, the rest keep base precision (Sec. 3). | [quantization.cpp](src/quantization.cpp) | [test_exploit_quantization.cpp](tests/test_exploit_quantization.cpp) |
| 149 | **Progressive Residual-Sign Quantization** | [arXiv:2611.31089](https://arxiv.org/abs/2611.31089) | Training-free progressive residual-sign quantization: sign steps on the Gaussian residual reduce error per stage (Sec. 3). | [quantization.cpp](src/quantization.cpp) | [test_progressive_residual.cpp](tests/test_progressive_residual.cpp) |
| 150 | **SBVR BitVector Quantization** | [arXiv:2509.18172](https://arxiv.org/abs/2509.18172) | BitVector representation: quantized weights decomposed into bit-planes whose weighted sum reconstructs them (Sec. 3). | [quantization.cpp](src/quantization.cpp) | [test_sbvr_bitplanes.cpp](tests/test_sbvr_bitplanes.cpp) |
| 151 | **Activation Denoising** | [arXiv:2610.07522](https://arxiv.org/abs/2610.07522) | Activation denoising by soft-thresholding sub-noise magnitudes before quantization (Sec. 3). | [quantization.cpp](src/quantization.cpp) | [test_activation_denoising.cpp](tests/test_activation_denoising.cpp) |
| 152 | **Geometry-Preserving Binary Alignment** | [arXiv:2512.21651](https://arxiv.org/abs/2512.21651) | Geometry-preserving binary alignment: least-squares scale keeps the quantized vector parallel to the original (Sec. 3). | [quantization.cpp](src/quantization.cpp) | [test_geometry_preserving.cpp](tests/test_geometry_preserving.cpp) |
| 153 | **Influence-Inspired Spectral Rotations** | [arXiv:2605.25203](https://arxiv.org/abs/2605.25203) | Pairwise spectral rotations spread outlier energy before extreme low-bit quantization, cutting the peak factor (Sec. 3). | [quantization.cpp](src/quantization.cpp) | [test_spectral_rotation.cpp](tests/test_spectral_rotation.cpp) |
| 154 | **Quantization Trade-off Selection** | [arXiv:2606.27205](https://arxiv.org/abs/2606.27205) | Multi-objective quantization trade-off: argmin of normalized error/latency/energy score (Sec. 4). | [quantization.cpp](src/quantization.cpp) | [test_quant_tradeoff.cpp](tests/test_quant_tradeoff.cpp) |
| 155 | **Self-Speculative Masked Diffusion** | [arXiv:2510.03929](https://arxiv.org/abs/2510.03929) | Confidence-ordered masked-diffusion unmasking rounds for self-speculative parallel decoding (Sec. 3). | [spec_attn.cpp](src/spec_attn.cpp) | [test_masked_diffusion_spec.cpp](tests/test_masked_diffusion_spec.cpp) |
| 156 | **Prompt-Based Speculative Decoding for GEC** | [arXiv:2612.01605](https://arxiv.org/abs/2612.01605) | Prompt-conditioned draft-source selection for grammatical error correction by task tag and exemplar similarity (Sec. 3). | [spec_attn.cpp](src/spec_attn.cpp) | [test_prompt_spec_gec.cpp](tests/test_prompt_spec_gec.cpp) |
| 157 | **ELIAS Adaptive Speculation** | [arXiv:2612.13901](https://arxiv.org/abs/2612.13901) | Acceptance-rate-adaptive draft length, clamped to [min,max] and monotonic in acceptance (Sec. 3). | [spec_attn.cpp](src/spec_attn.cpp) | [test_elias_adaptive_spec.cpp](tests/test_elias_adaptive_spec.cpp) |
| 158 | **Speculative Sampling Acceptance** | [arXiv:2203.16487](https://arxiv.org/abs/2203.16487) | Exact speculative sampling with residual resampling on rejection (Sec. 2). | [spec_attn.cpp](src/spec_attn.cpp) | [test_speculative_sampling.cpp](tests/test_speculative_sampling.cpp) |
| 159 | **Secure Speculative Decoding** | [arXiv:2610.08678](https://arxiv.org/abs/2610.08678) | Trust-gated draft acceptance by target top-k rank and probability floor (Sec. 3). | [spec_attn.cpp](src/spec_attn.cpp) | [test_secure_spec_decoding.cpp](tests/test_secure_spec_decoding.cpp) |
| 160 | **Multilingual Speculation Length** | [arXiv:2605.30580](https://arxiv.org/abs/2605.30580) | Language-fertility-scaled draft length to counter multilingual acceptance disparity (Sec. 3). | [spec_attn.cpp](src/spec_attn.cpp) | [test_multilingual_spec.cpp](tests/test_multilingual_spec.cpp) |
| 161 | **Relaxed Speculative Acceptance** | [arXiv:2607.08690](https://arxiv.org/abs/2607.08690) | Beta-relaxed draft acceptance relative to the target maximum probability (Sec. 3). | [spec_attn.cpp](src/spec_attn.cpp) | [test_relaxed_spec_acceptance.cpp](tests/test_relaxed_spec_acceptance.cpp) |
| 162 | **Speculative Decoding Disparity** | [arXiv:2510.02128](https://arxiv.org/abs/2510.02128) | Group acceptance-rate disparity audit (max-min) for disparate speculative-decoding impact (Sec. 4). | [spec_attn.cpp](src/spec_attn.cpp) | [test_spec_disparity.cpp](tests/test_spec_disparity.cpp) |
| 163 | **Mistletoe Collapse Detection** | [arXiv:2605.14005](https://arxiv.org/abs/2605.14005) | Statistical acceptance-collapse detection via running mean-minus-k-sigma threshold (Sec. 3). | [spec_attn.cpp](src/spec_attn.cpp) | [test_mistletoe_detection.cpp](tests/test_mistletoe_detection.cpp) |
| 164 | **ASR MoE Dynamic Downsampling** | [arXiv:2606.10439](https://arxiv.org/abs/2606.10439) | Confidence-adaptive frame downsampling factor before MoE routing (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_asr_moe_downsample.cpp](tests/test_asr_moe_downsample.cpp) |
| 165 | **Vision MoE Routing Balance** | [arXiv:2601.15021](https://arxiv.org/abs/2601.15021) | Routing generalization diagnostic: normalized entropy of expert load distribution (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_vision_moe_balance.cpp](tests/test_vision_moe_balance.cpp) |
| 166 | **GEM Graph-Enhanced MoE** | [arXiv:2605.04449](https://arxiv.org/abs/2605.04449) | Expert-graph smoothing of routing weights toward neighbor means (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_gem_graph_moe.cpp](tests/test_gem_graph_moe.cpp) |
| 167 | **Task-Conditioned Routing Signatures** | [arXiv:2603.11114](https://arxiv.org/abs/2603.11114) | Cosine-similarity routing from task signatures to expert centroids (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_task_signature_routing.cpp](tests/test_task_signature_routing.cpp) |
| 168 | **Bayesian MoE Uncertainty** | [arXiv:2511.08968](https://arxiv.org/abs/2511.08968) | Expert-disagreement predictive variance as Bayesian MoE uncertainty (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_bayesian_moe.cpp](tests/test_bayesian_moe.cpp) |
| 169 | **Canonical Top-k MoE Routing** | [arXiv:2507.11181](https://arxiv.org/abs/2507.11181) | Canonical per-token top-k expert routing by router logits (Sec. 2). | [moe_router.cpp](src/moe_router.cpp) | [test_canonical_topk_routing.cpp](tests/test_canonical_topk_routing.cpp) |
| 170 | **LEMoE Edit-Locality Routing** | [arXiv:2406.20030](https://arxiv.org/abs/2406.20030) | Edit-scope-gated routing to edit experts vs frozen base experts (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_lemoe_routing.cpp](tests/test_lemoe_routing.cpp) |
| 171 | **EvoMoE Expert Evolution** | [arXiv:2505.23830](https://arxiv.org/abs/2505.23830) | Usage-threshold expert retirement with most-used-expert protection (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_evomoE_evolution.cpp](tests/test_evomoE_evolution.cpp) |
| 172 | **Enterprise Retrieval Expert Selection** | [arXiv:2407.06718](https://arxiv.org/abs/2407.06718) | Retrieval-relevance expert selection with base-expert fallback (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_enterprise_expert.cpp](tests/test_enterprise_expert.cpp) |
| 173 | **WDMoE Expert Placement** | [arXiv:2405.03131](https://arxiv.org/abs/2405.03131) | Latency-minimizing expert-to-node placement for wireless-distributed MoE (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_wdmoe_placement.cpp](tests/test_wdmoe_placement.cpp) |
| 174 | **WDMoE Latency-Aware Routing** | [arXiv:2411.06681](https://arxiv.org/abs/2411.06681) | Score-minus-penalized-latency expert routing for distributed MoE (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_wdmoe_routing.cpp](tests/test_wdmoe_routing.cpp) |
| 175 | **FactorLLM Knowledge Factorization** | [arXiv:2408.11855](https://arxiv.org/abs/2408.11855) | Router-weighted knowledge-factor vector combination (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_factorllm.cpp](tests/test_factorllm.cpp) |
| 176 | **SciDFM Domain-Conditioned Routing** | [arXiv:2409.18412](https://arxiv.org/abs/2409.18412) | Deterministic per-domain sparse expert-subset masks for science MoE (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_scidfm_domain.cpp](tests/test_scidfm_domain.cpp) |
| 177 | **MoELoRA Contrastive Selection** | [arXiv:2402.12851](https://arxiv.org/abs/2402.12851) | Contrastive-margin LoRA expert selection against the mean of rivals (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_moelora_selection.cpp](tests/test_moelora_selection.cpp) |
| 178 | **Network MoE Congestion-Aware Routing** | [arXiv:2402.09756](https://arxiv.org/abs/2402.09756) | Load-penalized expert routing score/(1+load) for network optimization (Sec. 3). | [moe_router.cpp](src/moe_router.cpp) | [test_netmoe_routing.cpp](tests/test_netmoe_routing.cpp) |
| 179 | **MambaMIM Token Interpolation** | [arXiv:2408.08070](https://arxiv.org/abs/2408.08070) | Convex temporal-neighbor interpolation of masked SSM token states (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_mambamim_interpolation.cpp](tests/test_mambamim_interpolation.cpp) |
| 180 | **Linear-Attention Forgetting Bound** | [arXiv:2602.23197](https://arxiv.org/abs/2602.23197) | Rational in-context retention bound under fine-tuning steps (Sec. 4). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_linear_attention_forgetting.cpp](tests/test_linear_attention_forgetting.cpp) |
| 181 | **RWKV Point-Cloud Mixing** | [arXiv:2511.09878](https://arxiv.org/abs/2511.09878) | k-NN spatial neighbor feature averaging for point-cloud token mixing (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_rwkv_pointcloud_mix.cpp](tests/test_rwkv_pointcloud_mix.cpp) |
| 182 | **MambaCSP Hybrid Channel Gate** | [arXiv:2604.21957](https://arxiv.org/abs/2604.21957) | Per-channel SSM-vs-attention hybrid gating by score threshold (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_mambacsp_channel_gate.cpp](tests/test_mambacsp_channel_gate.cpp) |
| 183 | **Audio Mamba Bidirectional Smoothing** | [arXiv:2406.03344](https://arxiv.org/abs/2406.03344) | Forward/backward decayed accumulation averaged for symmetric audio context (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_audio_mamba_bidir.cpp](tests/test_audio_mamba_bidir.cpp) |
| 184 | **Bi-Mamba+ Alpha Mixing** | [arXiv:2404.15772](https://arxiv.org/abs/2404.15772) | Alpha-weighted forward/backward scan mixing for bidirectional forecasting (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_bimamba_plus.cpp](tests/test_bimamba_plus.cpp) |
| 185 | **Mamba-in-Mamba Nested Scan** | [arXiv:2403.02148](https://arxiv.org/abs/2403.02148) | Nested block-context (outer) plus residual (inner) two-level Mamba scan (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_mamba_in_mamba.cpp](tests/test_mamba_in_mamba.cpp) |
| 186 | **Vision Mamba Scan Order** | [arXiv:2401.09417](https://arxiv.org/abs/2401.09417) | Bidirectional row-major-plus-reverse 2D scan order for visual SSMs (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_vision_mamba_order.cpp](tests/test_vision_mamba_order.cpp) |
| 187 | **Differential Mamba** | [arXiv:2507.06204](https://arxiv.org/abs/2507.06204) | Common-mode subtraction y = x - beta*mean(x) for differential SSM states (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_differential_mamba.cpp](tests/test_differential_mamba.cpp) |
| 188 | **SF-Mamba Direction Selection** | [arXiv:2603.16423](https://arxiv.org/abs/2603.16423) | Endpoint-energy single-direction scan selection for vision SSMs (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_sfmamba_direction.cpp](tests/test_sfmamba_direction.cpp) |
| 189 | **Mamba-FSCIL Prototype Classification** | [arXiv:2407.06136](https://arxiv.org/abs/2407.06136) | Cosine-prototype few-shot classification over SSM embeddings (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_mambafscil_prototype.cpp](tests/test_mambafscil_prototype.cpp) |
| 190 | **Mamba-Sea Multi-Scale Pooling** | [arXiv:2504.17515](https://arxiv.org/abs/2504.17515) | Global-to-local multi-scale mean pooling into one augmented descriptor (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_mambasea_multiscale.cpp](tests/test_mambasea_multiscale.cpp) |
| 191 | **U-Shape Mamba Levels** | [arXiv:2504.13499](https://arxiv.org/abs/2504.13499) | U-shaped down-to-bottleneck-and-up token-count path for diffusion SSMs (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_ushape_mamba_levels.cpp](tests/test_ushape_mamba_levels.cpp) |
| 192 | **DeepMine-Mamba Dilution Rescaling** | [arXiv:2606.08781](https://arxiv.org/abs/2606.08781) | 1/sqrt(t) rescaling of accumulated SSM states against information dilution (Sec. 3). | [ssm_gdn.cpp](src/ssm_gdn.cpp) | [test_deepmine_dilution.cpp](tests/test_deepmine_dilution.cpp) |
| 193 | **Megatron Column-Parallel Partition** | [arXiv:1909.08053](https://arxiv.org/abs/1909.08053) | Column-parallel hidden-dimension partitioning across tensor-parallel ranks (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_megatron_partition.cpp](tests/test_megatron_partition.cpp) |
| 194 | **Scaled Dot-Product Attention** | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | Scaled dot-product attention softmax(QK^T/sqrt(d))V over flat matrices (Sec. 3.2.1). | [paged_cache.cpp](src/paged_cache.cpp) | [test_scaled_dot_product_attention.cpp](tests/test_scaled_dot_product_attention.cpp) |
| 195 | **FlashAttention Vector Tiles** | [arXiv:2608.18656](https://arxiv.org/abs/2608.18656) | Tiled online-softmax attention with running-max rescaling, equivalent to dense attention (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_flashattention_vector_tiles.cpp](tests/test_flashattention_vector_tiles.cpp) |
| 196 | **FLASH-D Hidden Division** | [arXiv:2505.14201](https://arxiv.org/abs/2505.14201) | Newton-refined approximate reciprocal hides the softmax division (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_flashd_hidden_division.cpp](tests/test_flashd_hidden_division.cpp) |
| 197 | **SystolicAttention Steps** | [arXiv:2507.11331](https://arxiv.org/abs/2507.11331) | Systolic wavefront step and attention FLOP accounting for fused tiles (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_systolic_attention.cpp](tests/test_systolic_attention.cpp) |
| 198 | **Representation Shift for FlashAttention** | [arXiv:2508.00367](https://arxiv.org/abs/2508.00367) | Row-max representation shift applied to attention scores before exp (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_representation_shift.cpp](tests/test_representation_shift.cpp) |
| 199 | **Fused Exp2-Multiply** | [arXiv:2505.14314](https://arxiv.org/abs/2505.14314) | Integer/fraction-split fused exp2 with Taylor fractional polynomial (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_fused_exp2.cpp](tests/test_fused_exp2.cpp) |
| 200 | **Vectorized Schraudolph Exp** | [arXiv:2510.06834](https://arxiv.org/abs/2510.06834) | Schraudolph integer-bit-trick vector exp approximation (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_vector_exp_approx.cpp](tests/test_vector_exp_approx.cpp) |
| 201 | **Rank-Factorized Implicit Bias Projection** | [arXiv:2603.06738](https://arxiv.org/abs/2603.06738) | Two-step low-rank xAB projection with inner-rank bottleneck (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_rank_factorized_projection.cpp](tests/test_rank_factorized_projection.cpp) |
| 202 | **Hybrid Float-Log Exp** | [arXiv:2511.00295](https://arxiv.org/abs/2511.00295) | Fp-exp/log-domain tail hybrid exponential evaluation (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_hybrid_float_log_exp.cpp](tests/test_hybrid_float_log_exp.cpp) |
| 203 | **FlashAttention IO Cost Model** | [arXiv:2412.03317](https://arxiv.org/abs/2412.03317) | Closed-form HBM traffic comparison of tiled FA vs materialized attention (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_flashattention_io_cost.cpp](tests/test_flashattention_io_cost.cpp) |
| 204 | **BF16 Asymmetry Rounding** | [arXiv:2609.34272](https://arxiv.org/abs/2609.34272) | BF16 round-to-nearest-even bit masking and its tie asymmetry (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_bf16_asymmetry.cpp](tests/test_bf16_asymmetry.cpp) |
| 205 | **Long-Vector Tile Reorientation** | [arXiv:2610.29489](https://arxiv.org/abs/2610.29489) | Contiguous-axis tile transposition for long-vector attention units (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_reorient_vector_axis.cpp](tests/test_reorient_vector_axis.cpp) |
| 206 | **Register-Blocked FA Tile Sizing** | [arXiv:2602.11016](https://arxiv.org/abs/2602.11016) | Register-budget-derived attention tile row sizing (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_register_blocked_fa.cpp](tests/test_register_blocked_fa.cpp) |
| 207 | **Cachemir Homomorphic Packed Ops** | [arXiv:2602.11470](https://arxiv.org/abs/2602.11470) | Slot-packed homomorphic ciphertext addition modulo q (Sec. 3). | [paged_cache.cpp](src/paged_cache.cpp) | [test_cachemir_homomorphic.cpp](tests/test_cachemir_homomorphic.cpp) |
| — | **FlashAttention & PagedAttention** | [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) / [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | CPU tiled online softmax attention over physical KV blocks with $O(1)$ scratch workspace. | [transformer_ops.hpp](include/transformer_ops.hpp) (`TransformerOps::paged_attention_decode`) | [test_forward_pass_orchestration.py](tests/test_forward_pass_orchestration.py) |
| — | **Sarathi-Serve & Medusa / EAGLE-2** | [arXiv:2308.16369](https://arxiv.org/abs/2308.16369) / [arXiv:2401.10774](https://arxiv.org/abs/2401.10774) / [arXiv:2402.12567](https://arxiv.org/abs/2402.12567) | Interleaved decode + chunked prefill scheduler and speculative draft verification loop. | [nexus_engine.cpp](src/nexus_engine.cpp), [transformer_engine.cpp](src/transformer_engine.cpp) | [test_continuous_batch.py](tests/test_continuous_batch.py) |
| — | **KV Leak Prevention & CuMetal** | [arXiv:2506.09713](https://arxiv.org/abs/2506.09713) / [Lulzx/cuda-metal](https://github.com/Lulzx/cuda-metal) | RAII move-only `BlockLease` guards, post-order Radix release & Apple Silicon CUDA-to-Metal translation bridge. | [paged_cache.hpp](include/paged_cache.hpp), [nexus_backend.cpp](src/nexus_backend.cpp) | [test_prefix_cache.py](tests/test_prefix_cache.py), [test_hardware_backends.py](tests/test_hardware_backends.py) |

### C++ Paper Feature Usage Examples

```cpp
#include "transformer_engine.hpp"
#include "spec_attn.hpp"
#include "louver.hpp"

// 1. Enable ScoutAttention (#6, layer-ahead CPU pre-scoring)
engine.set_scout_attention_enabled(true, /*top_k_blocks=*/4);

// 2. Enable UNIQUE (#8, training-free top-k sparse attention with mean + alpha*std)
engine.set_unique_sparse_enabled(true, /*top_k_blocks=*/8, /*std_offset_alpha=*/1.0f);

// 3. Enable FastMTP (#9, single position-shared MTP head recursive drafting)
nexus::FastMtpConfig fast_cfg;
fast_cfg.num_draft_steps = 4;
fast_cfg.decay_beta = 0.6f;
engine.set_fast_mtp_enabled(true, fast_cfg);
auto drafts = engine.predict_mtp_draft(current_token, position, 4);
auto verify = engine.forward_speculative_verify(current_token, position, drafts, block_table, 0.0f);

// 4. SpecAttn (#4, verification-guided draft page pruning)
nexus::SpecAttnIndexer spec_indexer;
auto page_scores = nexus::SpecAttnIndexer::aggregate_page_attention_scores(attn_weights, n_q, seq_len, block_table.size());
spec_indexer.record_verification_attention(layer_idx, kv_head_idx, block_table, page_scores, /*ema_alpha=*/0.5f);
auto draft_part = spec_indexer.select_draft_pages(layer_idx, kv_head_idx, block_table);

// 5. Louver (#5, halfspace range search <q, k> >= tau with zero false negatives)
nexus::LouverIndexer louver(nexus::LouverConfig{/*num_subspaces=*/4, /*threshold_tau=*/1.5f, /*verify_exact_keys=*/true});
louver.index_blocks(layer_idx, kv_head_idx, block_table, *kv_mgr, head_dim);
auto range_part = louver.range_search_halfspace(q_vec, head_dim, 1.5f, block_table, *kv_mgr, layer_idx, kv_head_idx, /*recent=*/1);
```

---

## Directory Structure

```
nexus_engine/
├── include/
│   ├── dak_offload.hpp            # DAK TMA descriptors, roofline planner & congestion control
│   ├── detokenizer.hpp            # Zero-copy GGUF vocabulary & byte-fallback detokenizer
│   ├── disaggregated_pipeline.hpp # PD disaggregation, ESP-MTP candidate tree & Scout recall
│   ├── fast_mtp.hpp               # FastMTP position-shared MTP weights & eh_proj fusion
│   ├── forward_pass.hpp           # Transformer forward-pass orchestration declarations
│   ├── louver.hpp                 # Louver halfspace range-search bounding-ball sparse indexer
│   ├── memory_tier.hpp            # Tier 0/Tier 1 manager + ScoutAttention CPU pre-scoring queue
│   ├── model_loader.hpp           # SafeTensors, GGUF v2/v3 zero-copy mmap parsers
│   ├── moe_router.hpp             # Dynamic MoE expert streaming & top-k routing
│   ├── nexus_abi.h                # Clean C ABI exports
│   ├── nexus_backend.hpp          # Hardware compute backends (CUDA, Metal, ROCm, SYCL, CPU)
│   ├── nexus_common.hpp           # Platform detection, aligned types, hardware profiles
│   ├── paged_cache.hpp            # PagedAttention KV pool, Radix prefix tree & TriAttention/TurboQuant metadata
│   ├── partition_manager.hpp      # Spin centroid indexer, Head-Wise page views & Bucketed LRU ring
│   ├── quantization.hpp           # SIMD dequant/GEMV (Q4_0/Q8_0/Q5_K/Q6_K/MXFP4) & TurboQuant 3-bit kernels
│   ├── spec_attn.hpp              # SpecAttn verification-guided sparse draft indexer
│   ├── ssm_gdn.hpp                # Gated DeltaNet SSM recurrent layer & O(1) snapshot/restore
│   ├── transformer_engine.hpp     # Full transformer forward, MTP tree/FastMTP & sparse attention integrations
│   ├── transformer_ops.hpp        # RMSNorm, RoPE, PagedAttention, SwiGLU, Softmax, GEMV
│   └── unique_attn.hpp            # UNIQUE training-free top-k sparse page indexer (mean + std offset)
├── src/
│   ├── dak_offload.cu             # Hardware TMA offload planner & async bulk transfer bridge
│   ├── detokenizer.cpp            # GGUF token table lookup & byte decoding
│   ├── fast_mtp.cpp               # FastMTP shared weight resolution & decay loss helpers
│   ├── forward_pass.cpp           # Continuous & interleaved forward-pass execution
│   ├── louver.cpp                 # Louver bounding-ball construction & halfspace verification
│   ├── main_bench.cpp             # Standalone C++ benchmark binary
│   ├── memory_tier.cpp            # UMA zero-copy, Linux THP mmap, VirtualAlloc & Scout worker loop
│   ├── model_loader.cpp           # SafeTensors & GGUF zero-copy memory-mapped loader
│   ├── moe_router.cpp             # Top-k expert streaming & shared-expert gating
│   ├── nexus_abi.cpp              # C ABI implementations
│   ├── nexus_backend.cpp          # Backend implementations & dynamic device registry
│   ├── nexus_engine.cpp           # DisaggregatedControlPlane & Scout stale-index recall
│   ├── paged_cache.cpp            # Radix prefix tree matching, rollback & block allocator
│   ├── quantization.cpp           # Vectorized NEON/AVX2 GEMV, MXFP4 & TurboQuant FWHT/QJL kernels
│   ├── spec_attn.cpp              # Verification softmax aggregation & draft page selection
│   ├── ssm_gdn.cpp                # Gated DeltaNet SSM state update kernels
│   ├── transformer_engine.cpp     # End-to-end forward pass, TurboQuant/UNIQUE/Scout/MTP execution
│   └── unique_attn.cpp            # UNIQUE page mean/std indexing & soft-mask computation
├── python/
│   └── nexus_llm/
│       ├── __init__.py
│       ├── bindings.py            # ctypes bridge to native shared library
│       ├── memory_manager.py      # Python parameter tiering & prefetch controller
│       ├── universal_loader.py    # Python universal format loader
│       ├── prefix_cache.py        # Radix tree prefix caching
│       ├── continuous_batcher.py  # Iteration scheduler + speculative decoding
│       ├── disaggregated_plane.py # PD Disaggregation control plane
│       ├── server.py              # OpenAI-compatible FastAPI REST/SSE server
│       └── benchmark.py           # Live local hardware benchmark harness
├── bindings/
│   ├── rust/                      # Rust FFI crate (nexus-infer)
│   │   ├── Cargo.toml
│   │   └── src/lib.rs
│   └── csharp/                    # C# .NET P/Invoke client
│       └── NexusInfer.cs
├── tests/                         # Full C++ (22 suites) and Python (9 suites) automated tests
├── .github/
│   └── workflows/
│       └── ci.yml                 # Multi-platform CI (macOS, Ubuntu, Windows)
├── build.sh                       # Universal POSIX build script (macOS & all Linux distros)
├── build.bat                      # Windows build script (Zig / MSVC)
├── CMakeLists.txt                 # Cross-platform CMake configuration
├── Makefile                       # Cross-platform Makefile
├── pyproject.toml                 # Standard Python packaging configuration
├── setup.py                       # Python setup script
├── PLATFORM_CAPABILITIES_AND_PERFORMANCE.md # In-depth hardware analysis
└── README.md
```

---

## Build & Installation Guide

### 1. Build Native C++ Engine

#### macOS (Apple Silicon M1–M5 Ultra & Intel)
Requires Xcode Command Line Tools (`xcode-select --install`):
```bash
cd nexus_engine
chmod +x build.sh
./build.sh
```
Or build using standard Make:
```bash
make -j$(sysctl -n hw.ncpu)
```

#### Linux (Ubuntu / Debian / RHEL / Rocky / Fedora / Arch / Alpine)
```bash
cd nexus_engine
chmod +x build.sh
./build.sh
```

Distribution package managers will automatically be detected:
- **Ubuntu/Debian**: `sudo apt update && sudo apt install -y build-essential cmake`
- **RHEL/CentOS/Rocky**: `sudo dnf groupinstall -y "Development Tools" && sudo dnf install -y cmake gcc-c++`
- **Arch Linux**: `sudo pacman -S --needed base-devel cmake`
- **Alpine Linux**: `apk add --no-cache g++ cmake make linux-headers`

#### Windows
Run the bundled build script (supports Zig or MSVC `cl.exe`):
```cmd
cd nexus_engine
build.bat
```
Or build with CMake:
```cmd
cmake -B build -S .
cmake --build build --config Release
```

---

### 2. Run Standalone Native Benchmark
```bash
# macOS / Linux
./nexus_bench

# Windows
nexus_bench.exe
```

Example console output:
```
================================================================
   NEXUS-LLM HIGH-THROUGHPUT TIERED INFERENCE ENGINE BENCHMARK  
   Active Accelerator + Inactive Host RAM Dynamic Offloader     
================================================================
[Nexus Engine] Engine initialized successfully.
[Platform HW]  Operating System       : Apple macOS Darwin
[Platform HW]  CPU Architecture       : ARM64 (Apple Silicon M-Series)
[Platform HW]  Vector Engine          : ARM NEON 128-bit + Apple AMX
[Platform HW]  Unified Memory (UMA)   : YES (Zero-Copy Enabled)
[Platform HW]  Transparent HugePages  : NO
[Platform HW]  Hardware Concurrency   : 12 threads
[Platform HW]  Theoretical Peak BW    : 410 GB/s
[Platform HW]  Performance Profile    : Apple Silicon Zero-Copy UMA Tier (Shared DRAM bus, 0 PCIe latency)
----------------------------------------------------------------
[Nexus Engine] Tier 0 (Active Working Set): 512 MB
[Nexus Engine] Tier 1 (Host RAM Residency): 4096 MB
```

---

### 3. Install Python Package
```bash
cd nexus_engine
pip install -e .
```

Run unit tests:
```bash
python -m unittest discover -s tests
```

Run Python live hardware benchmark:
```bash
python -m nexus_engine.python.nexus_llm.benchmark
```

---

### 4. Start OpenAI-Compatible Server
Start the local FastAPI serving engine:
```bash
python -m nexus_engine.python.nexus_llm.server
```
The server listens on `http://localhost:8000`.

#### Test Chat Completion
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nexus-llm",
    "messages": [
      {"role": "system", "content": "You are NexusLLM."},
      {"role": "user", "content": "Explain memory tiering in LLM inference."}
    ],
    "max_tokens": 128,
    "stream": false
  }'
```

#### Query Detected Platform Capabilities
```bash
curl http://localhost:8000/v1/platform
```

#### Query Local Engine Health & Memory Statistics
```bash
curl http://localhost:8000/v1/status
```

---

## SDK Usage Examples

### Python SDK
```python
from nexus_engine.python.nexus_llm.bindings import NexusNativeEngine

# 512 MB Active Working Buffer, 8 GB Host RAM Inactive Buffer
engine = NexusNativeEngine(tier0_mb=512, tier1_mb=8192)

# Inspect detected platform capabilities
caps = engine.get_platform_capabilities()
print(f"Platform: {caps.os_name} | Arch: {caps.cpu_arch} | UMA: {caps.is_unified_memory}")

# Load model weights into Host RAM
engine.load_model("models/my_model.gguf")

# Submit request for continuous batch decode
prompt = [101, 2054, 2003, 102]
engine.submit_request("req-001", prompt, max_new_tokens=64)

# Step continuous iteration
count, tokens = engine.step_continuous_batch(max_out=16)
print(f"Generated tokens: {tokens}")

engine.close()
```

### Rust SDK (`bindings/rust`)
```rust
use nexus_infer::NexusEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 512 MB Tier 0, 8192 MB Tier 1
    let engine = NexusEngine::new(512, 8192, 4096)?;

    let caps = NexusEngine::get_platform_capabilities();
    println!("Platform: {} | Vector ISA: {}", caps.os_name, caps.vector_isa_name);

    engine.load_model("models/my_model.safetensors")?;
    engine.submit_request("req-1", &[101, 200, 300], 64)?;

    let tokens = engine.step_continuous_batch(16);
    println!("Generated: {:?}", tokens);

    Ok(())
}
```

### C# / .NET SDK (`bindings/csharp`)
```csharp
using System;
using NexusInfer;

class Program
{
    static void Main()
    {
        var caps = NexusEngineInstance.GetPlatformCapabilities();
        Console.WriteLine($"Running on: {caps.OsName} ({caps.CpuArch}) - UMA: {caps.IsUnifiedMemory}");

        using (var engine = new NexusEngineInstance(tier0Mb: 512, tier1Mb: 8192))
        {
            engine.LoadModel("models/my_model.gguf");
            engine.SubmitRequest("req-1", new int[] { 101, 200, 300 }, maxNewTokens: 64);

            int[] outBuf = new int[16];
            int count = engine.StepBatch(outBuf);
            Console.WriteLine($"Generated {count} tokens");
        }
    }
}
```

---

## Privacy & Telemetry Policy

NexusLLM is **100% strictly air-gapped and offline**:
- **Zero Telemetry**: No tracking, phone-home, external reporting, usage analytics, or telemetry code of any kind.
- **Zero Cloud Leakage**: All tensor computations, prefix caches, weights, and memory metrics execute strictly within your local hardware RAM and compute device.

---

## License

This project is licensed under the **Red Panda License v1.0** (source-available), replacing the previous Apache-2.0 terms. Commercial use by people or organizations in the United States or the European Union — including their affiliates and subsidiaries worldwide — requires the Licensor's prior written permission; all other regions may use the software commercially under the license terms. See the [LICENSE](LICENSE) file for the full text.
