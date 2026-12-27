# NexusLLM Benchmarks — 14B-A3B MoE Reference (RTX 4060 Laptop 8 GB)

## Why NexusLLM Over Static Layer Offloaders (`llama.cpp`)
Static offload engines (`llama.cpp -ngl N`) dump entire layer blocks (including inactive routed MoE experts) into VRAM or fall back to slow CPU execution when constrained to small VRAM budgets:
- **Max-Speed Hybrid Mode** (`vram_reserve=448 MiB`): Saturates GPU memory bandwidth with SM 8.9 PTX kernels, CUDA Graphs, pinned DMA, AVX-512 overflow MoE, and **ExpertFlow** hot-expert VRAM caching — reaching **57.87 tok/s median / 58.02 tok/s peak** (**3.77×** faster than `llama.cpp -ngl 28`, and up to **60.88 tok/s** with opt-in secondary expert skipping).
- **SAEE Management Mode** (`--saee` / `vram_budget=1112 MiB`): Delivers **60%+ VRAM reduction** (`1,106–1,112 MiB` out of `~8.2 GiB`, leaving **`~6.0 GiB` VRAM free** on an 8 GB GPU) by placing active output/prefix working sets and **ExpertFlow** hot experts in Tier-0 VRAM while executing overflow experts in place on Host RAM via multi-threaded AVX-512 kernels — still delivering **15.47–21.58 tok/s** on short prompts and **425–627 ms** cold load.

---

## Hardware & Reference Workload
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (`8,187.5 MiB` VRAM, SM 8.9 Ada Lovelace)
- **CPU**: AMD Ryzen 7 7840HS (8 physical cores / 16 threads, AVX-512F+BW+VL)
- **OS**: Windows 11 (WDDM)
- **Workload**: Public **14B-A3B MXFP4 MoE GGUF** reference model (`~8.2 GiB` quantized payload)

---

## 1. Sustained Generation Benchmarks vs. `llama.cpp`

| Engine / Mode | VRAM Used | Load (ms) | Prefill (tok/s) | Decode Median / Peak (tok/s) | vs `llama.cpp` |
|---|---|---:|---:|---:|---:|
| `llama-completion.exe -ngl 0` (CPU only) | ~0 MiB | 1,332.2 | 44.69 | 10.86 | 0.71× vs `-ngl 28` |
| `llama-completion.exe -ngl 3 -no-cnv` | ~1.1 GiB | 1,748.8 | 27.28 | 11.97 | 0.78× vs `-ngl 28` |
| `llama-completion.exe -ngl 28` (max GPU fit) | >6 GiB | 6,479.5 | 14.98 | 15.40 | 1.00× (baseline) |
| **NexusLLM SAEE (`vram_budget=1112`, 64-tok)** | **1,111.5 MiB (60%+ saved)** | **437.3** | **21.15** | **15.03 / 18.87** | **1.23× peak** (**1.58×** vs `-ngl 3`) |
| **NexusLLM SAEE (`vram_budget=1112`, 128-tok)** | **1,111.5 MiB (60%+ saved)** | **626.6** | **20.07** | **20.12 / 21.58** | **1.40× peak** (**1.80×** vs `-ngl 3`) |
| **NexusLLM Exact Parity (`vram_reserve=448`, 128-tok)** | 6,633.3 MiB | 2,992.3 | **68.66** | **58.51 / 59.65** | **3.87× decode** (**4.58× prefill**) |
| **NexusLLM + `ExpertSkipping=0.30` (opt-in)** | 6,634.0 MiB | 3,024.3 | **74.02** (**75.9 peak**) | **57.83 / 60.88** | **3.95× decode** (**5.07× prefill**) |

---

## 2. Unified Self-Optimizing Engine vs. `llama.cpp` (`scripts/compare_llama_nexus.py`, `262` prompt tokens -> EOS)

Sequential one-by-one benchmark after applying a system personality prompt (`--system-prompt`), combining **Predictive Weight Streaming (5–10 token horizon)**, **Elastic Tiering (sliding confidence-streak VRAM expansion)**, **Zero-Copy Pinned Async DMA (`cuMemcpyHtoDAsync` + `libcufile` GDS probe)**, and **Dual-Stream Compute-Communication Overlap (`copy_stream` + `cuStreamWaitEvent`)**:

| Engine / Configuration | Status | Wall (s) | Load (ms) | VRAM Used | Free VRAM | Decode (tok/s) | Telemetry |
|---|---|---:|---:|---|---:|---:|---|
| `llama.cpp (-ngl 28 -no-cnv)` | `ok` (639 tok) | 32.68 | 4,716.9 | >6 GiB | <1 GiB | 28.50 | — |
| **NexusLLM Unified Self-Optimizing Engine** | `ok` (570 tok) | **27.44** | **828.1** (**5.70×**) | **3,262.7 MiB (60.4% saved)** | **4,094.0 MiB** | **32.27** (**1.13×**) | `717` hot slots (`elastic_exp=5`), `prefetches=3,895`, `pred_hits=126,404`, `dma=True`, `overlap=True` |

---

## Reproduce

```powershell
$env:NEXUS_MODEL_PATH="path\to\model.gguf"
$env:LLAMA_BIN="path\to\llama-completion.exe"
python scripts\compare_llama_nexus.py --max-tokens 768 --timeout 180 --out-json docs\llama_vs_nexus_results.json
```
