# NexusLLM Management Architecture & `model.management` Workflow

NexusLLM unifies model-side layout preparation (**`model.management` converter**) with an execution-time **Self-Optimizing Elastic Management Engine** across **Tier 0 (GPU VRAM)**, **Tier 1 (Pinned Zero-Copy Host DMA)**, and **Tier 2 (`MFlashKV` 4 KiB NVMe SSD)**.

---

## Management Architecture Workflow

```mermaid
flowchart LR
    subgraph Convert["1. Model-Side Optimization (model.management)"]
        M["GGUF / model.safetensors / .pt / .onnx"] --> L["UniversalModelLoader<br/>(Qwen4 / Kimi K3 / GLM / MiniMax)"]
        L --> O["ModelManagementConverter<br/>- Tensor Role Classification<br/>- 4 KiB MFlashKV Page Alignment<br/>- Predictive Warmup & Shard Audit"]
        O --> B[".management Bundle"]
    end

    subgraph Runtime["2. Self-Optimizing Unified Engine Runtime"]
        T0["Tier 0: GPU VRAM<br/>Non-Expert Attn/SSM + Elastic Hot-Expert Slab"]
        T1["Tier 1: Host Pinned DMA<br/>32-Slot Ring Buffer + mmap Overflow"]
        T2["Tier 2: MFlashKV NVMe<br/>4 KiB Page-Aligned Sparse Offload"]
    end

    subgraph Overlap["3. Per-Token Execution & Compute-Comm Overlap"]
        C["Compute Stream (c.stream)<br/>CUDA Graphs + Attn/GDN + Shared Experts"]
        P["Predictive Weight Streamer<br/>Hidden-State EMA + 5-10 Tok Lookahead"]
        E["Elastic Tier Controller<br/>Confidence Streak >= 3 -> Live Slab Expand"]
        D["Copy Stream (c.copy_stream)<br/>cuMemcpyHtoDAsync + cuEventRecord"]
        C -->|Layer l Hidden State| P
        P -->|Top-K Predicted Experts| D
        E -->|Dynamic Expand / Shrink| T0
        D -->|cuStreamWaitEvent| C
    end

    B --> Runtime
    T1 -->|Async Pinned DMA| D
    T2 -->|Sparse Prefetch| T1
```

---

## Key Components

1. **[`python/nexus_llm/model_management.py`](../python/nexus_llm/model_management.py)**:
   - Parses `.gguf`, `model.safetensors` (single or sharded), `.pt`/`.bin`, `.onnx`, or full Hugging Face model directories.
   - Classifies tensors into `tier0_gpu_pinned` (attention/SSM, shared experts, norms, LM head), `tier1_host_dma` (routed MoE experts), and `tier2_nvme_4k` (embeddings / sparse KV blocks aligned to `4096` B boundaries), and audits multi-shard SafeTensors completeness.
2. **Unified Self-Optimizing Engine ([`include/qwen35_moe_engine.hpp`](../include/qwen35_moe_engine.hpp) & [`src/qwen35_moe_engine.cpp`](../src/qwen35_moe_engine.cpp))**:
   - **Predictive Weight Streaming**: Hidden-state trajectory EMA + strided next-layer router lookahead (`5–10` token horizon) with `+3` hysteresis and 64-token LFU aging.
   - **Elastic Tiering**: Dynamic slab expansion (`cuMemAlloc` + `cuMemcpyDtoDAsync`) triggered automatically on routing confidence streaks while holding **>= 60%** VRAM reduction.
   - **Zero-Copy Transfers**: `cuMemHostRegister` + 32-slot page-locked DMA bounce ring (`cuMemcpyHtoDAsync`) + Linux `libcufile.so` GDS probe.
   - **Compute-Communication Overlap**: Dual non-blocking CUDA streams (`c.stream` & `c.copy_stream`) synchronized via `cuEventRecord` / `cuStreamWaitEvent`.
