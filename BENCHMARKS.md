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

## 2. Timed Coding Evaluation (`scripts/compare_llama_nexus.py`, `234` prompt tokens -> EOS)

Prompt: *"Implement a function that finds the shortest contiguous subarray whose sum is at least a target value..."* (O(n) time/space, negative numbers, Python 3 + type hints + unit tests).

| Engine / Configuration | Status | Prompt Tokens | Generated Tokens | Load (ms) | Prefill (tok/s) | Decode (tok/s) | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `llama.cpp (-ngl 28 -no-cnv)` | `ok` | 234 | 571 | 4,871.6 | **169.52** | 27.45 | 31.16 |
| **NexusLLM SAEE (`vram_budget=1112 MiB`)** | `ok` | 234 | 562 | **416.5** (**11.70×**) | 17.61 | 13.15 | 57.96 |
| **NexusLLM Hybrid (`vram_reserve=448 MiB`)** | `ok` | 234 | 562 | 2,781.8 (**1.75×**) | 62.92 | **48.59** (**1.77×** vs `llama.cpp`) | **19.02** |

---

## Reproduce

```powershell
$env:NEXUS_MODEL_PATH="path\to\model.gguf"
$env:LLAMA_BIN="path\to\llama-completion.exe"
python scripts\compare_llama_nexus.py --max-tokens 768 --timeout 180 --out-json docs\llama_vs_nexus_results.json
```
