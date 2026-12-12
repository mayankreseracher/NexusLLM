# Implemented Manifest Papers in NexusLLM

This document tracks papers from `NexusLLM_literature_manifest.json` that are faithfully and testably implemented in NexusLLM.

| Manifest ID | Paper Title | arXiv ID | Bucket | Component | Implementation Files | Test Files | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2 | Efficient Memory Management for Large Language Model Serving with PagedAttention | [2309.06180](https://arxiv.org/abs/2309.06180) | 1 | `paged_cache` | `include/paged_cache.hpp`, `src/paged_cache.cpp`, `src/forward_pass.cpp`, `include/transformer_ops.hpp`, `python/nexus_llm/continuous_batcher.py` | `tests/test_paged_cache_validation.cpp`, `tests/test_prefix_cache.py` | full |
| 3 | H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models | [2306.14048](https://arxiv.org/abs/2306.14048) | 1 | `paged_cache` | `include/paged_cache.hpp`, `src/paged_cache.cpp` | `tests/test_heavy_hitter_eviction.cpp` | full |
| 48 | TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate | [2504.19874](https://arxiv.org/abs/2504.19874) | 2 | `quantization.cpp` | `include/quantization.hpp`, `src/quantization.cpp`, `include/paged_cache.hpp`, `src/transformer_engine.cpp`, `include/transformer_ops.hpp` | `tests/test_turboquant_step1.cpp`, `tests/test_quantization_audit.cpp` | full |
| 182 | FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness | [2205.14135](https://arxiv.org/abs/2205.14135) | 8 | `paged_cache` / `forward_pass` | `src/forward_pass.cpp`, `include/transformer_ops.hpp`, `src/dak_offload.cu` | `tests/test_paged_cache_validation.cpp` | full |
| 71 | EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty | [2401.15077](https://arxiv.org/abs/2401.15077) | 3 | `spec_attn` | `include/spec_attn.hpp`, `src/spec_attn.cpp` | `tests/test_eagle_draft.cpp` | full |
| 91 | Mixtral of Experts | [2401.04088](https://arxiv.org/abs/2401.04088) | 4 | `moe_router` | `include/moe_router.hpp`, `src/moe_router.cpp` | `tests/test_mixtral_routing.cpp` | full |
| 92 | DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models | [2401.06066](https://arxiv.org/abs/2401.06066) | 4 | `moe_router` | `include/moe_router.hpp`, `src/moe_router.cpp` | `tests/test_deepseek_moe_routing.cpp` | full |
| 93 | Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity | [2101.03961](https://arxiv.org/abs/2101.03961) | 4 | `moe_router` | `include/moe_router.hpp`, `src/moe_router.cpp` | `tests/test_switch_routing.cpp` | full |
| 141 | Mamba: Linear-Time Sequence Modeling with Selective State Spaces | [2312.00752](https://arxiv.org/abs/2312.00752) | 6 | `ssm_gdn` | `include/ssm_gdn.hpp`, `src/ssm_gdn.cpp` | `tests/test_mamba_selective_scan.cpp` | full |
| 46 | GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers | [2210.17323](https://arxiv.org/abs/2210.17323) | 2 | `quantization.cpp` | `include/quantization.hpp`, `src/quantization.cpp` | `tests/test_gptq_quantize.cpp` | full |
| 47 | QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs | [2404.00456](https://arxiv.org/abs/2404.00456) | 2 | `quantization.cpp` | `include/quantization.hpp`, `src/quantization.cpp` | `tests/test_quarot_rotation.cpp` | full |
| 72 | Fast Inference from Transformers via Speculative Decoding | [2211.17192](https://arxiv.org/abs/2211.17192) | 3 | `spec_attn` | `include/spec_attn.hpp`, `src/spec_attn.cpp` | `tests/test_speculative_decoding.cpp` | full |
| 130 | DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving | [2401.09670](https://arxiv.org/abs/2401.09670) | 5 | `disaggregated_plane` | `python/nexus_llm/disaggregated_plane.py` | `tests/test_distserve_planner.py` | full |
| 157 | BucketServe: Bucket-Based Dynamic Batching for Smart and Efficient LLM Inference Serving | [2507.17120](https://arxiv.org/abs/2507.17120) | 7 | `continuous_batcher` | `python/nexus_llm/continuous_batcher.py` | `tests/test_bucketserve_scheduler.py` | full |
| 183 | FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning | [2307.08691](https://arxiv.org/abs/2307.08691) | 8 | `paged_cache` / `transformer_ops` | `include/transformer_ops.hpp` | `tests/test_flash_attention2_decode.cpp` | full |
| 181 | FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision | [2407.08608](https://arxiv.org/abs/2407.08608) | 8 | `paged_cache` / `transformer_ops` | `include/transformer_ops.hpp` | `tests/test_flash_attention3_decode.cpp` | full |
| 1 | vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention | [2405.04437](https://arxiv.org/abs/2405.04437) | 1 | `paged_cache` | `include/paged_cache.hpp`, `src/paged_cache.cpp` | `tests/test_vattention_mapper.cpp` | full |
| 27 | PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling | [2406.02069](https://arxiv.org/abs/2406.02069) | 1 | `paged_cache` | `include/paged_cache.hpp`, `src/paged_cache.cpp` | `tests/test_pyramid_kv.cpp` | full |
| 11 | MiniCache: KV Cache Compression in Depth Dimension for Large Language Models | [2405.14366](https://arxiv.org/abs/2405.14366) | 1 | `paged_cache` | `include/paged_cache.hpp`, `src/paged_cache.cpp` | `tests/test_minicache_slerp.cpp` | full |

manifest papers implemented: 19 / 200
